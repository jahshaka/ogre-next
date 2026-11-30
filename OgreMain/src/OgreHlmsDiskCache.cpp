/*
-----------------------------------------------------------------------------
This source file is part of OGRE-Next
    (Object-oriented Graphics Rendering Engine)
For the latest info, see http://www.ogre3d.org/

Copyright (c) 2000-2014 Torus Knot Software Ltd

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in
all copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN
THE SOFTWARE.
-----------------------------------------------------------------------------
*/

#include "OgreStableHeaders.h"

#include "OgreHlmsDiskCache.h"

#include "Hash/MurmurHash3.h"

#include "OgreGpuProgramManager.h"
#include "OgreHlmsManager.h"
#include "OgreLogManager.h"
#include "OgreProfiler.h"
#include "OgreRenderSystem.h"
#include "OgreStringConverter.h"
#include "Threading/OgreThreads.h"

#if OGRE_PLATFORM == OGRE_PLATFORM_APPLE_IOS
#    include "iOS/macUtils.h"
#endif

#include <algorithm>
#include <limits>
#include <atomic>
#include <type_traits>

namespace Ogre
{
    static const uint16 c_hlmsDiskCacheVersion = 7u;  // 7: HlmsPassPso::numViews

    HlmsDiskCache::HlmsDiskCache( HlmsManager *hlmsManager ) :
        mTemplatesOutOfDate( false ),
        mHlmsManager( hlmsManager )
    {
    }
    //-----------------------------------------------------------------------------------
    HlmsDiskCache::~HlmsDiskCache() { clearCache(); }
    //-----------------------------------------------------------------------------------
    void HlmsDiskCache::clearCache()
    {
        mTemplatesOutOfDate = false;
        memset( mCache.templateHash, 0, sizeof( mCache.templateHash ) );
        mCache.type = 255;
        mCache.sourceCode.clear();
        mCache.pso.clear();
        mCache.datablockCustomPieceFiles.clear();
        mShaderProfile.clear();

        mNativeShadingLangVer = 0u;
        mPrecisionMode = Hlms::PrecisionFull32;
        mFastShaderBuildHack = true;
        mJahIncrementalValid = false;   // (Jahshaka) appendFrom starts over
        mJahLiveConsumed = mJahLiveCopied = 0u;
    }
    //-----------------------------------------------------------------------------------
    //-----------------------------------------------------------------------------------
    //-----------------------------------------------------------------------------------
    HlmsDiskCache::SourceCode::SourceCode() : mergedCache( HlmsPropertyVec(), 0 ) {}
    //-----------------------------------------------------------------------------------
    HlmsDiskCache::SourceCode::SourceCode( const Hlms::ShaderCodeCache &shaderCodeCache ) :
        mergedCache( shaderCodeCache.mergedCache )
    {
        for( size_t i = 0; i < NumShaderTypes; ++i )
        {
            if( shaderCodeCache.shaders[i] )
                this->sourceFile[i] = shaderCodeCache.shaders[i]->getSource();
        }
    }
    //-----------------------------------------------------------------------------------
    HlmsDiskCache::Pso::Pso() : renderableCache( HlmsPropertyVec(), 0 ) {}
    //-----------------------------------------------------------------------------------
    HlmsDiskCache::Pso::Pso( const Hlms::RenderableCache &srcRenderableCache,
                             const Hlms::PassCache &srcPassCache, const HlmsCache *srcPsoCache ) :
        renderableCache( srcRenderableCache ),
        passProperties( srcPassCache.properties ),
        pso( srcPsoCache->pso ),
        macroblock( *srcPsoCache->pso.macroblock ),
        blendblock( *srcPsoCache->pso.blendblock )
    {
    }
    //-----------------------------------------------------------------------------------
    //-----------------------------------------------------------------------------------
    //-----------------------------------------------------------------------------------
    void HlmsDiskCache::copyFrom( Hlms *hlms )
    {
        // (Jahshaka) A WHOLE COPY = an incremental one from nothing, in one call.
        clearCache();
        appendFrom( hlms, std::numeric_limits<size_t>::max() );
    }
    //-----------------------------------------------------------------------------------
    size_t HlmsDiskCache::appendFrom( Hlms *hlms, size_t maxEntries, size_t *outCopied )
    {
        // (Jahshaka, FRAME-MONITOR-DOOR-1) THE INCREMENTAL COPY. copyFrom deep-copied every shader's source strings
        // of a dirty Hlms on every save (1.4-1.7 ms per Hlms measured, in the render frame that ran the save). The
        // code cache is APPEND-ONLY between clears (Hlms::clearShaderCache bumps its generation), so this object
        // keeps what it copied and copies, under hlms->mMutex, only the entries past the ones it holds — at most
        // `maxEntries` of them per call. A moved generation starts it over — and generations are unique process-wide
        // (Hlms.cpp), so another Hlms, even one re-registered at the same type, is a moved generation. When caught up it
        // re-copies the rest whole (the header, the custom piece files, the deferred entries, the PSO list: <= 0.07
        // ms measured) and returns 0; else it returns how many entries are still to copy.
        if( !mJahIncrementalValid || mJahGeneration != hlms->getShaderCodeCacheGeneration() ||
            mCache.type != hlms->getType() )
        {
            clearCache();
            mJahIncrementalValid = true;
            mJahGeneration = hlms->getShaderCodeCacheGeneration();
            mCache.type = hlms->getType();
        }
        // The tail past the live entries is the previous call's deferred entries: re-copied when caught up.
        mCache.sourceCode.resize( mJahLiveCopied );

        size_t remaining = 0u, copied = 0u;
        DatablockCustomPiecesCacheVec deferredPieces;   // read under the lock, written after the live list
        {
            // Copy shaders. (ASYNC-SHADERS-1: under the Hlms mutex — the asynchronous compiler's
            // threads append to the code cache while the main thread saves it.)
            ScopedLock lock( hlms->mMutex );
            const size_t total = hlms->mShaderCodeCache.size();
            if( total < mJahLiveConsumed )
            {
                // Shorter without a new generation breaks the append-only law: start over, never index past it.
                mCache.sourceCode.clear();
                mJahLiveConsumed = mJahLiveCopied = 0u;
            }
            const size_t endIdx = mJahLiveConsumed + std::min( maxEntries, total - mJahLiveConsumed );
            Hlms::ShaderCodeCacheVec::const_iterator itor = hlms->mShaderCodeCache.begin() + ptrdiff_t( mJahLiveConsumed );
            Hlms::ShaderCodeCacheVec::const_iterator endt = hlms->mShaderCodeCache.begin() + ptrdiff_t( endIdx );
            for( ; itor != endt; ++itor )
            {
                bool bCacheable = true;

                for( size_t i = 0u; i < CustomPieceStage::NumCustomPieceStages; ++i )
                {
                    const int32 customPieceName =
                        hlms->getProperty( itor->mergedCache.setProperties,
                                           HlmsBaseProp::_DatablockCustomPieceShaderName[i] );
                    if( customPieceName &&
                        !hlms->isDatablockCustomPieceFileCacheable( customPieceName ) )
                    {
                        bCacheable = false;
                    }
                }

                if( bCacheable )
                {
                    SourceCode sourceCode( *itor );
                    sourceCode.jahLive = static_cast<size_t>( itor - hlms->mShaderCodeCache.begin() );
                    mCache.sourceCode.push_back( sourceCode );
                }
            }

            copied = endIdx - mJahLiveConsumed;
            mJahLiveConsumed = endIdx;
            mJahLiveCopied = mCache.sourceCode.size();
            remaining = total - endIdx;
            if( !remaining )
            {
                // (Jahshaka, F10) THE USE FLAGS, refreshed when caught up: a recipe copied by an earlier save may have
                // been drawn since (one bool a copied entry, under the lock this copy holds).
                for( size_t i = 0u; i < mJahLiveCopied; ++i )
                {
                    SourceCode &copy = mCache.sourceCode[i];
                    if( copy.jahLive < total )
                        copy.jahUsed = hlms->mShaderCodeCache[copy.jahLive].jahUsed;
                }
                // (Jahshaka) THE ENTRIES applyTo KEPT ASIDE (Hlms::mDiskCacheDeferred), written back while their
                // piece is still unknown to this session: a piece this session registered had its entries compiled
                // back into the code cache (Hlms::jahRestoreDeferredEntries, saved above with it) or dropped as stale,
                // so its kept entries — and its old checksum — are not saved beside them.
                for( const Hlms::DiskCacheDeferredPiece &kept : hlms->mDiskCacheDeferredPieces )
                {
                    const int32 nameHash = static_cast<int32>( IdString( kept.filename ).getU32Value() );
                    if( hlms->mDatablockCustomPieceFiles.find( nameHash ) !=
                        hlms->mDatablockCustomPieceFiles.end() )
                    {
                        continue;
                    }
                    DatablockCustomPiecesCache cacheEntry;
                    cacheEntry.filename = kept.filename;
                    cacheEntry.resourceGroup = kept.resourceGroup;
                    cacheEntry.sourceCodeHash[0] = kept.sourceCodeHash[0];
                    cacheEntry.sourceCodeHash[1] = kept.sourceCodeHash[1];
                    deferredPieces.push_back( cacheEntry );
                }
                for( const Hlms::DiskCacheDeferredEntry &kept : hlms->mDiskCacheDeferred )
                {
                    bool allUnknown = true;
                    for( size_t i = 0u; i < CustomPieceStage::NumCustomPieceStages && allUnknown; ++i )
                    {
                        const int32 customPieceName = hlms->getProperty(
                            kept.mergedCache.setProperties, HlmsBaseProp::_DatablockCustomPieceShaderName[i] );
                        if( customPieceName && hlms->mDatablockCustomPieceFiles.find( customPieceName ) !=
                                                   hlms->mDatablockCustomPieceFiles.end() )
                        {
                            allUnknown = false;
                        }
                    }
                    if( !allUnknown )
                        continue;
                    SourceCode sourceCode;
                    sourceCode.mergedCache = kept.mergedCache;
                    for( size_t i = 0u; i < NumShaderTypes; ++i )
                        sourceCode.sourceFile[i] = kept.sourceFile[i];
                    mCache.sourceCode.push_back( sourceCode );
                }
            }
        }
        if( outCopied )
            *outCopied = copied;
        if( remaining )
            return remaining;

        mShaderProfile = hlms->getShaderProfile();
        mNativeShadingLangVer = hlms->getRenderSystem()->getNativeShadingLanguageVersion();
        mPrecisionMode = hlms->getSupportedPrecisionMode();
        mFastShaderBuildHack = hlms->getFastShaderBuildHack();
        hlms->getTemplateChecksum( mCache.templateHash );

        {
            // Copy datablock's custom pieces
            // (Those that came from files. The ones from memory cannot be cached).
            mCache.datablockCustomPieceFiles.clear();
            mCache.datablockCustomPieceFiles.reserve( hlms->mDatablockCustomPieceFiles.size() );
            for( const auto &itPair : hlms->mDatablockCustomPieceFiles )
            {
                const Hlms::DatablockCustomPieceFile &customPieceFile = itPair.second;
                if( customPieceFile.isCacheable() )
                {
                    DatablockCustomPiecesCache cacheEntry;
                    cacheEntry.filename = customPieceFile.filename;
                    cacheEntry.resourceGroup = customPieceFile.resourceGroup;
                    customPieceFile.getCodeChecksum( cacheEntry.sourceCodeHash );
                    mCache.datablockCustomPieceFiles.emplace_back( cacheEntry );
                }
            }
        }

        // ...and the deferred pieces after the live list, as copyFrom always wrote them.
        mCache.datablockCustomPieceFiles.insert( mCache.datablockCustomPieceFiles.end(), deferredPieces.begin(),
                                                 deferredPieces.end() );

        {
            // Copy PSOs (whole, every call that is caught up: no strings, <= 0.07 ms measured)
            mCache.pso.clear();
            mCache.pso.reserve( hlms->mShaderCache.size() );
            HlmsCacheVec::const_iterator itor = hlms->mShaderCache.begin();
            HlmsCacheVec::const_iterator endt = hlms->mShaderCache.end();

            while( itor != endt )
            {
                const uint32 finalHash = ( *itor )->hash;

                const uint32 renderableIdx = ( finalHash >> HlmsBits::RenderableShift ) &  //
                                             (uint32)HlmsBits::RenderableMask;
                const uint32 passIdx = ( finalHash >> HlmsBits::PassShift ) &  //
                                       (uint32)HlmsBits::PassMask;
                // const uint32 inputLayout    = (finalHash >> HlmsBits::InputLayoutShift) & //
                //                              (uint32)HlmsBits::InputLayoutMask;

                bool bCacheable = true;

                // THE TWO INDICES ARE READ OUT OF A 32-BIT HASH AND USED RAW
                // (Jahshaka). `finalHash` packs the Hlms type in 3 bits, the
                // renderable index in 21 and the PASS index in 8 — and the pass
                // index is the one with no headroom: `Hlms::preparePassHashFinal`
                // appends to `mPassCache` for every distinct set of pass
                // properties a session ever produces and shifts the index into
                // those 8 bits guarded by nothing but an `assert`, which is
                // compiled out of every release build. An editor that opens
                // scenes, enters and leaves play and rebuilds compositor
                // workspaces reaches 256 combinations in minutes; entry 256 then
                // spills straight into the renderable field, and THIS loop reads
                // `mRenderableCache[garbage]` — a SIGSEGV at address 0 inside
                // `getProperty`'s `std::lower_bound`, from the periodic disk-cache
                // save, over a cache that was merely too large.
                //
                // Skip the entry and say so. The cache is still written, without
                // the entries whose indices cannot be resolved; a shader that
                // cannot be described is a slower next run, not a dead process.
                if( renderableIdx >= hlms->mRenderableCache.size() ||
                    passIdx >= hlms->mPassCache.size() )
                {
                    // Everything the next diagnosis needs is in this one line:
                    // the hash, both indices against both sizes, and the TYPE
                    // the hash itself claims — because a hash whose type does
                    // not match the Hlms it was filed under would name the cause
                    // outright (a renderable hashed against one Hlms and
                    // rendered through another).
                    LogManager::getSingleton().logMessage(
                        "HlmsDiskCache: skipping shader cache entry " +
                            StringConverter::toString( ( *itor )->hash ) +
                            " - its renderable index (" + StringConverter::toString( renderableIdx ) +
                            " of " + StringConverter::toString( hlms->mRenderableCache.size() ) +
                            ") or pass index (" + StringConverter::toString( passIdx ) + " of " +
                            StringConverter::toString( hlms->mPassCache.size() ) +
                            ") is out of range. The hash claims Hlms type " +
                            StringConverter::toString( ( finalHash >> HlmsBits::HlmsTypeShift ) &
                                                       (uint32)HlmsBits::HlmsTypeMask ) +
                            " and this is type " + StringConverter::toString( hlms->getType() ) +
                            ". The disk cache will be saved without it.",
                        LML_CRITICAL );
                    ++itor;
                    continue;
                }

                for( size_t i = 0u; i < CustomPieceStage::NumCustomPieceStages; ++i )
                {
                    const int32 customPieceName =
                        hlms->getProperty( hlms->mRenderableCache[renderableIdx].setProperties,
                                           HlmsBaseProp::_DatablockCustomPieceShaderName[i] );
                    if( customPieceName &&
                        !hlms->isDatablockCustomPieceFileCacheable( customPieceName ) )
                    {
                        bCacheable = false;
                    }
                }

                // A SHADER THAT FAILED TO COMPILE LEAVES AN ENTRY WITH NO PSO
                // (Jahshaka). Hlms::createShaderCacheEntry adds the cache entry
                // before the backend builds the PSO, so when the compile throws
                // (a bad property combination, a driver rejecting the source)
                // the entry survives with a default-constructed HlmsPso whose
                // macroblock and blendblock are null — and this copy
                // dereferences both. Saving the disk cache then crashed the
                // process over a shader that had merely failed: skip the entry
                // and say so, once per cache copy.
                // (ASYNC-SHADERS-1) An entry the asynchronous compiler is still building has no
                // PSO YET: it is skipped too, and said for what it is (it is saved next time).
                if( bCacheable && ( ( *itor )->flags & ( HLMS_CACHE_FLAGS_ASYNC_PENDING |
                                                          HLMS_CACHE_FLAGS_COMPILATION_REQUESTED |
                                                          HLMS_CACHE_FLAGS_COMPILATION_REQUIRED ) ) )
                {
                    bCacheable = false;
                    LogManager::getSingleton().logMessage(
                        "HlmsDiskCache: shader cache entry " +
                        StringConverter::toString( ( *itor )->hash ) +
                        " is still being built (pending) - skipped this save",
                        LML_TRIVIAL );
                }
                if( bCacheable && ( !( *itor )->pso.macroblock || !( *itor )->pso.blendblock ) )
                {
                    bCacheable = false;
                    LogManager::getSingleton().logMessage(
                        "HlmsDiskCache: skipping shader cache entry " +
                            StringConverter::toString( ( *itor )->hash ) +
                            " - it has no PSO (its shader failed to compile). The disk cache will "
                            "be saved without it.",
                        LML_CRITICAL );
                }

                if( bCacheable )
                {
                    Pso pso( hlms->mRenderableCache[renderableIdx], hlms->mPassCache[passIdx], *itor );
                    mCache.pso.push_back( pso );
                }
                ++itor;
            }
        }
        return 0u;
    }
    //-----------------------------------------------------------------------------------
    struct CompilerJobParams
    {
        Hlms *hlms;
        std::atomic<uint32> currentEntry;
        uint32 numEntries;
        const HlmsDiskCache::SourceCode *sourceCode;
        bool templatesOutOfDate;
        bool exceptionFound;                   // GUARDED_BY( mutex )
        std::exception_ptr threadedException;  // GUARDED_BY( mutex )
        LightweightMutex mutex;

        CompilerJobParams( Hlms *_hlms, const HlmsDiskCache::SourceCodeVec &_sourceCode,
                           bool _templatesOutOfDate ) :
            hlms( _hlms ),
            currentEntry( 0u ),
            numEntries( static_cast<uint32>( _sourceCode.size() ) ),
            sourceCode( _sourceCode.data() ),
            templatesOutOfDate( _templatesOutOfDate ),
            exceptionFound( false )
        {
        }
    };
    //-----------------------------------------------------------------------------------
    static unsigned long compileShadersThread( ThreadHandle *threadHandle )
    {
        Threads::SetThreadName( threadHandle,
                                "ShCmplr#" + StringConverter::toString( threadHandle->getThreadIdx() ) );

        CompilerJobParams &jobParams =
            *reinterpret_cast<CompilerJobParams *>( threadHandle->getUserParam() );

        HlmsDiskCache::_compileShadersThread( jobParams, threadHandle->getThreadIdx() );
        return 0u;
    }
    THREAD_DECLARE( compileShadersThread );
    //-----------------------------------------------------------------------------------
    void HlmsDiskCache::_compileShadersThread( CompilerJobParams &jobParams, const size_t threadIdx )
    {
#ifdef OGRE_SHADER_THREADING_BACKWARDS_COMPATIBLE_API
#    ifdef OGRE_SHADER_THREADING_USE_TLS
        Hlms::msThreadId = static_cast<uint32>( threadIdx );
#    endif
#endif

        // (Jahshaka, the use defect) A REPLAY IS NO USE: this thread's finds and adds of microcode mark none; a draw's
        // first find of a replayed recipe marks its programs' (Hlms::createShaderCacheEntry, makeAsyncPsoJob)
        GpuProgramManager::JahReplayScope replay;
        Hlms *hlms = jobParams.hlms;
        const uint32 numEntries = jobParams.numEntries;
        const bool templatesOutOfDate = jobParams.templatesOutOfDate;
        const HlmsDiskCache::SourceCode *sourceCode = jobParams.sourceCode;

        while( true )
        {
            const uint32 idx = jobParams.currentEntry++;
            if( idx >= numEntries )
                break;

            try
            {
                // Compile shaders
                if( !templatesOutOfDate )
                {
                    // Templates haven't changed, send the Hlms-processed shader code for compilation
                    hlms->_compileShaderFromPreprocessedSource(
                        sourceCode[idx].mergedCache, sourceCode[idx].sourceFile, idx, threadIdx );
                }
                else
                {
                    // Templates have changed, they need to be run through the Hlms
                    // preprocessor again before they can be compiled again
                    Hlms::ShaderCodeCache shaderCodeCache( sourceCode[idx].mergedCache.pieces );
                    shaderCodeCache.mergedCache.setProperties =
                        sourceCode[idx].mergedCache.setProperties;
                    hlms->compileShaderCode( shaderCodeCache, idx, threadIdx );
                }
            }
            catch( Exception & )
            {
                ScopedLock lock( jobParams.mutex );
                // We can only report one exception.
                if( !jobParams.exceptionFound )
                {
                    // Force the other threads to stop iterating. We're aborting.
                    jobParams.currentEntry.store( jobParams.numEntries, std::memory_order_relaxed );
                    jobParams.exceptionFound = true;
                    jobParams.threadedException = std::current_exception();
                }
            }
        }
    }
    //-----------------------------------------------------------------------------------
    void HlmsDiskCache::applyTo( Hlms *hlms, const size_t requestedThreads )
    {
        // (ASYNC-SHADERS-1) The Hlms' thread slots above kAsyncTidBase belong to the
        // asynchronous compiler: a bigger pool is clamped, never an error (a 128-thread machine).
        const size_t numThreads = std::min<size_t>( requestedThreads, Hlms::kAsyncTidBase );
        LogManager::getSingleton().logMessage( "Applying HlmsDiskCache " +
                                               StringConverter::toString( hlms->getType() ) );

        if( mCache.type != hlms->getType() )
        {
            LogManager::getSingleton().logMessage(
                "WARNING: The cached Hlms is for type " + StringConverter::toString( mCache.type ) +
                " but it is being applied to Hlms type: " +
                StringConverter::toString( hlms->getType() ) + ". HlmsDiskCache won't be applied." );
            return;
        }

        if( mShaderProfile != hlms->getShaderProfile() )
        {
            mTemplatesOutOfDate = true;
            LogManager::getSingleton().logMessage(
                "INFO: The cached Hlms is for shader profile in '" + mShaderProfile +
                "' but it does not match the current one '" + hlms->getShaderProfile() +
                "'. HlmsDiskCache won't be applied." );
            return;
        }

        if( !mTemplatesOutOfDate &&
            mNativeShadingLangVer != hlms->getRenderSystem()->getNativeShadingLanguageVersion() )
        {
            mTemplatesOutOfDate = true;
            LogManager::getSingleton().logMessage(
                "INFO: mNativeShadingLangVer has changed from '" +
                StringConverter::toString( mNativeShadingLangVer ) + "' to the current value '" +
                StringConverter::toString( hlms->getRenderSystem()->getNativeShadingLanguageVersion() ) +
                "'. This increases loading times." );
        }

        if( !mTemplatesOutOfDate && mPrecisionMode != hlms->getSupportedPrecisionMode() )
        {
            mTemplatesOutOfDate = true;
            LogManager::getSingleton().logMessage(
                "INFO: mPrecisionMode has changed from '" + StringConverter::toString( mPrecisionMode ) +
                "' to the current value '" +
                StringConverter::toString( hlms->getSupportedPrecisionMode() ) +
                "'. This increases loading times." );
        }

        if( !mTemplatesOutOfDate && mFastShaderBuildHack != hlms->getFastShaderBuildHack() )
        {
            mTemplatesOutOfDate = true;
            LogManager::getSingleton().logMessage(
                "INFO: mFastShaderBuildHack has changed from '" +
                StringConverter::toString( mFastShaderBuildHack ) + "' to the current value '" +
                StringConverter::toString( hlms->getFastShaderBuildHack() ) +
                "'. This increases loading times." );
        }

        {
            uint64 currentHash[2];
            hlms->getTemplateChecksum( currentHash );
            if( mCache.templateHash[0] != currentHash[0] || mCache.templateHash[1] != currentHash[1] )
            {
                mTemplatesOutOfDate = true;
                LogManager::getSingleton().logMessage(
                    "WARNING: The cached Hlms is out of date. The templates have changed. "
                    "We will parse the templates again. If you experience crashes or shader "
                    "compiler errors, delete the cache." );
            }
        }

        hlms->clearShaderCache();

        // (Jahshaka) A MISSING PIECE COSTS ITS OWN ENTRIES, NEVER THE CACHE. Upstream aborted the
        // whole Hlms cache on the first custom piece file it could not open ("We could in theory
        // recover from this error if we iterate through all the cache entries and remove the ones
        // using this piece file"). A piece's file lives where the host registered it when a
        // material set it — a project's folder, a shader graph's emitted piece — so the next
        // session's boot, which loads the cache before any material exists, routinely cannot
        // open it, and one such entry threw away every other shader. Here the entries that name a
        // missing piece (by the filename hash the merged properties carry, one per stage) are
        // removed and the rest load; the piece's entries are rebuilt if a material sets it again.
        std::vector<int32> missingPieces;
        std::vector<Hlms::DiskCacheDeferredPiece> missingRecords;
        hlms->mDiskCacheDeferred.clear();
        hlms->mDiskCacheDeferredPieces.clear();
        for( const DatablockCustomPiecesCache &datablockPiece : mCache.datablockCustomPieceFiles )
        {
            Hlms::CachedCustomPieceFileStatus status = hlms->_addDatablockCustomPieceFile(
                datablockPiece.filename, datablockPiece.resourceGroup, datablockPiece.sourceCodeHash );
            switch( status )
            {
            case Hlms::CCPFS_Success:
                break;  // Everything OK, continue.
            case Hlms::CCPFS_OutOfDate:
                mTemplatesOutOfDate = true;
                LogManager::getSingleton().logMessage(
                    "WARNING: The cached Hlms is out of date. Datablock's custom piece file '" +
                    datablockPiece.filename + "' in resource group '" + datablockPiece.resourceGroup +
                    "' has changed. "
                    "We will parse the templates again. If you experience crashes or shader "
                    "compiler errors, delete the cache." );
                break;
            case Hlms::CCPFS_CriticalError:
                missingPieces.push_back(
                    static_cast<int32>( IdString( datablockPiece.filename ).getU32Value() ) );
                {
                    // The RECORD is kept with the entries or not at all: whether they are kept aside is decided
                    // after the loop (a later piece may find the templates out of date), and a record kept with
                    // no entry would be a "not registered yet" line on every load for ever.
                    Hlms::DiskCacheDeferredPiece kept;
                    kept.filename = datablockPiece.filename;
                    kept.resourceGroup = datablockPiece.resourceGroup;
                    kept.sourceCodeHash[0] = datablockPiece.sourceCodeHash[0];
                    kept.sourceCodeHash[1] = datablockPiece.sourceCodeHash[1];
                    missingRecords.push_back( kept );
                }
                break;
            }
        }

        if( !missingPieces.empty() )
        {
            const size_t before = mCache.sourceCode.size();
            const bool keepAside = !mTemplatesOutOfDate;
            SourceCodeVec::iterator newEnd = std::stable_partition(
                mCache.sourceCode.begin(), mCache.sourceCode.end(),
                [hlms, &missingPieces]( const SourceCode &entry )
                {
                    for( size_t i = 0u; i < CustomPieceStage::NumCustomPieceStages; ++i )
                    {
                        const int32 customPieceName =
                            hlms->getProperty( entry.mergedCache.setProperties,
                                               HlmsBaseProp::_DatablockCustomPieceShaderName[i] );
                        if( customPieceName &&
                            std::find( missingPieces.begin(), missingPieces.end(),
                                       customPieceName ) != missingPieces.end() )
                        {
                            return false;   // to the tail: kept aside, not compiled
                        }
                    }
                    return true;
                } );
            String names;
            for( const Hlms::DiskCacheDeferredPiece &kept : missingRecords )
                names += ( names.empty() ? "" : ", " ) + kept.resourceGroup + "/" + kept.filename;
            if( keepAside )
            {
                hlms->mDiskCacheDeferredPieces = missingRecords;
                for( SourceCodeVec::iterator it = newEnd; it != mCache.sourceCode.end(); ++it )
                {
                    Hlms::DiskCacheDeferredEntry kept;
                    kept.mergedCache = it->mergedCache;
                    for( size_t i = 0u; i < NumShaderTypes; ++i )
                        kept.sourceFile[i] = it->sourceFile[i];
                    hlms->mDiskCacheDeferred.push_back( kept );
                }
            }
            mCache.sourceCode.erase( newEnd, mCache.sourceCode.end() );
            // ONE line for the lot (the per-piece exception and warning are gone: a piece not registered yet is
            // the expected case for a cache a session that used it wrote).
            LogManager::getSingleton().logMessage(
                "HlmsDiskCache: " + StringConverter::toString( missingPieces.size() ) +
                " custom piece file(s) not registered yet; dropped " +
                StringConverter::toString( before - mCache.sourceCode.size() ) +
                " entries that use a missing custom piece file; " +
                StringConverter::toString( mCache.sourceCode.size() ) + " load." +
                ( keepAside ? " (kept for the next save)" : "" ) + " Pieces: " + names );
        }

        {
            CompilerJobParams jobParams( hlms, mCache.sourceCode, mTemplatesOutOfDate );

            // Compile shaders
            if( hlms->getRenderSystem()->supportsMultithreadedShaderCompilation() && numThreads > 1u )
            {
                hlms->_setNumThreads( numThreads );

                std::vector<ThreadHandlePtr> multiLoadWorkerThreads;
                multiLoadWorkerThreads.resize( numThreads );
                for( size_t i = 0u; i < numThreads; ++i )
                {
                    multiLoadWorkerThreads[i] =
                        Threads::CreateThread( THREAD_GET( compileShadersThread ), i, &jobParams );
                }

                Threads::WaitForThreads( multiLoadWorkerThreads.size(), multiLoadWorkerThreads.data() );
                multiLoadWorkerThreads.clear();
            }
            else
            {
                _compileShadersThread( jobParams, Hlms::kNoTid );
            }

            if( jobParams.exceptionFound )
            {
                hlms->clearShaderCache();
                std::rethrow_exception( jobParams.threadedException );
            }

            hlms->_setShadersGenerated( jobParams.numEntries );
        }

        {
            hlms->mRenderableCache.reserve( hlms->mRenderableCache.size() + mCache.pso.size() );

            PsoVec::const_iterator itor = mCache.pso.begin();
            PsoVec::const_iterator endt = mCache.pso.end();

            while( itor != endt )
            {
                // uint32 renderableHash = static_cast<uint32>( hlms->addRenderableCache(
                //        itor->renderableCache.setProperties, itor->renderableCache.pieces ) );

                // uint32 passHash = 0;
                {
                    Hlms::PassCache passCache;
                    passCache.passPso = itor->pso.pass;
                    passCache.properties = itor->passProperties;

                    // A CACHE FILE MUST NOT BE ABLE TO KILL A BOOT (Jahshaka lane
                    // HLMSBITS-1): this is the one caller that may hit the limit with
                    // no live scene behind it — a previous session's pass sets are
                    // replayed here before a frame is drawn — so it asks the appender
                    // NOT to throw and simply stops filling the cache. A slower start
                    // is the whole cost. (The third copy of the open-coded
                    // find-or-append, with the same compiled-out assert as the other
                    // two, is what this replaces.)
                    size_t passIdx = 0u;
                    if( !hlms->findOrAddPassCache( passCache, false, passIdx ) )
                        break;

                    // passHash = (uint32)passIdx << (uint32)HlmsBits::PassShift;
                }

                // const uint32 finalHash = renderableHash | passHash;
                // hlms->createShaderCacheEntry( renderableHash, passHash, finalHash, );

                ++itor;
            }
        }

        // (Jahshaka, SHADER-SYSTEM-1 stage 7a) CLEAN ONLY WHEN IN DATE: a re-parse through changed templates left the
        // Hlms dirty (every recipe it re-made, Hlms::compileShaderCode's push), so the next save rewrites the cache
        // with today's checksum; tagged clean here, it was never written back and EVERY later boot re-parsed again.
        if( !mTemplatesOutOfDate )
            hlms->_tagShaderCodeCacheUpToDate();
    }
    //-----------------------------------------------------------------------------------
    template <typename T>
    void write( DataStreamPtr &dataStream, const T &value )
    {
        dataStream->write( &value, sizeof( value ) );
    }
    template <>
    void write<bool>( DataStreamPtr &dataStream, const bool &value )
    {
        const uint8 valueAsU8 = value ? 1u : 0u;
        dataStream->write( &valueAsU8, sizeof( valueAsU8 ) );
    }
    //-----------------------------------------------------------------------------------
    void HlmsDiskCache::save( DataStreamPtr &dataStream, const IdString &hashedString )
    {
        write( dataStream, hashedString.mHash );
#if OGRE_DEBUG_STR_SIZE > 0
        const size_t strLength = strnlen( hashedString.mDebugString, OGRE_DEBUG_STR_SIZE );
        write<uint16>( dataStream, static_cast<uint16>( strLength ) );
        dataStream->write( hashedString.mDebugString, strLength );
#endif
    }
    //-----------------------------------------------------------------------------------
    void HlmsDiskCache::save( DataStreamPtr &dataStream, const String &string )
    {
        write<uint32>( dataStream, static_cast<uint32>( string.size() ) );
        dataStream->write( string.c_str(), string.size() );
    }
    //-----------------------------------------------------------------------------------
    void HlmsDiskCache::save( DataStreamPtr &dataStream, const HlmsPropertyVec &properties )
    {
        write<uint32>( dataStream, static_cast<uint32>( properties.size() ) );

        HlmsPropertyVec::const_iterator itor = properties.begin();
        HlmsPropertyVec::const_iterator endt = properties.end();

        while( itor != endt )
        {
            save( dataStream, itor->keyName );
            write( dataStream, itor->value );
            ++itor;
        }
    }
    //-----------------------------------------------------------------------------------
    void HlmsDiskCache::save( DataStreamPtr &dataStream, const Hlms::RenderableCache &renderableCache )
    {
        // Save the properties
        save( dataStream, renderableCache.setProperties );

        // Save the pieces
        for( size_t i = 0; i < NumShaderTypes; ++i )
        {
            write<uint32>( dataStream, static_cast<uint32>( renderableCache.pieces[i].size() ) );

            PiecesMap::const_iterator itor = renderableCache.pieces[i].begin();
            PiecesMap::const_iterator endt = renderableCache.pieces[i].end();

            while( itor != endt )
            {
                save( dataStream, itor->first );
                save( dataStream, itor->second );
                ++itor;
            }
        }
    }
    //-----------------------------------------------------------------------------------
    void HlmsDiskCache::jahEntryKey( const Hlms::RenderableCache &recipe, uint64 outKey[2] )
    {
        // A tagged byte stream of the properties (sorted by key, as the set holds them) and of every stage's pieces
        // (a map: sorted), hashed once.
        String bytes;
        const auto u32 = [&bytes]( uint32 v ) { bytes.append( reinterpret_cast<const char *>( &v ), sizeof( v ) ); };
        u32( static_cast<uint32>( recipe.setProperties.size() ) );
        for( const HlmsProperty &p : recipe.setProperties )
        {
            u32( p.keyName.getU32Value() );
            u32( static_cast<uint32>( p.value ) );
        }
        for( size_t i = 0; i < NumShaderTypes; ++i )
        {
            u32( static_cast<uint32>( recipe.pieces[i].size() ) );
            for( const PiecesMap::value_type &piece : recipe.pieces[i] )
            {
                u32( piece.first.getU32Value() );
                u32( static_cast<uint32>( piece.second.size() ) );
                bytes.append( piece.second );
            }
        }
        outKey[0] = outKey[1] = 0u;
        MurmurHash3_x64_128( bytes.data(), static_cast<int>( bytes.size() ), IdString::Seed, outKey );
    }
    //-----------------------------------------------------------------------------------
    void HlmsDiskCache::jahEntries( const std::function<void( const uint64 key[2], bool used )> &visit ) const
    {
        for( const SourceCode &entry : mCache.sourceCode )
        {
            uint64 key[2];
            jahEntryKey( entry.mergedCache, key );
            visit( key, entry.jahUsed );
        }
    }
    //-----------------------------------------------------------------------------------
    void HlmsDiskCache::saveTo( DataStreamPtr &dataStream )
    {
        saveTo( dataStream, std::function<bool( const uint64 *, bool )>() );
    }
    //-----------------------------------------------------------------------------------
    void HlmsDiskCache::saveTo( DataStreamPtr &dataStream,
                                const std::function<bool( const uint64 key[2], bool used )> &keep )
    {
        LogManager::getSingleton().logMessage( "Saving HlmsDiskCache to " + dataStream->getName() );

        write<uint16>( dataStream, c_hlmsDiskCacheVersion );
#if OGRE_DEBUG_STR_SIZE > 0
        write<uint16>( dataStream, OGRE_DEBUG_STR_SIZE );
#else
        write<uint16>( dataStream, 0 );
#endif
        write<uint16>( dataStream, OGRE_HASH_BITS );
        write( dataStream, mCache.templateHash );
        write( dataStream, mCache.type );
        save( dataStream, mShaderProfile );

        write<uint16>( dataStream, mNativeShadingLangVer );
        write<uint8>( dataStream, mPrecisionMode );
        write<bool>( dataStream, mFastShaderBuildHack );

        write<uint32>( dataStream, static_cast<uint32>( mCache.datablockCustomPieceFiles.size() ) );
        for( const DatablockCustomPiecesCache &datablockPiece : mCache.datablockCustomPieceFiles )
        {
            write( dataStream, datablockPiece.sourceCodeHash );
            save( dataStream, datablockPiece.filename );
            save( dataStream, datablockPiece.resourceGroup );
        }

        {
            // Save shaders
            // (Jahshaka, F10) only those `keep` answers for, when given one: decided first, so the count leads.
            std::vector<bool> kept( mCache.sourceCode.size(), true );
            uint32 numKept = static_cast<uint32>( mCache.sourceCode.size() );
            if( keep )
            {
                for( size_t i = 0u; i < mCache.sourceCode.size(); ++i )
                {
                    uint64 key[2];
                    jahEntryKey( mCache.sourceCode[i].mergedCache, key );
                    kept[i] = keep( key, mCache.sourceCode[i].jahUsed );
                    numKept -= kept[i] ? 0u : 1u;
                }
            }
            write<uint32>( dataStream, numKept );

            SourceCodeVec::const_iterator itor = mCache.sourceCode.begin();
            SourceCodeVec::const_iterator endt = mCache.sourceCode.end();

            while( itor != endt )
            {
                if( !kept[static_cast<size_t>( itor - mCache.sourceCode.begin() )] )
                {
                    ++itor;
                    continue;
                }
                save( dataStream, itor->mergedCache );
                for( size_t i = 0; i < NumShaderTypes; ++i )
                    save( dataStream, itor->sourceFile[i] );

                ++itor;
            }
        }

        {
            // Save PSOs
            write<uint32>( dataStream, static_cast<uint32>( mCache.pso.size() ) );

            PsoVec::const_iterator itor = mCache.pso.begin();
            PsoVec::const_iterator endt = mCache.pso.end();

            while( itor != endt )
            {
                save( dataStream, itor->renderableCache );
                save( dataStream, itor->passProperties );

                write<uint32>( dataStream, static_cast<uint32>( itor->pso.vertexElements.size() ) );
                VertexElement2VecVec::const_iterator itElem = itor->pso.vertexElements.begin();
                VertexElement2VecVec::const_iterator enElem = itor->pso.vertexElements.end();

                while( itElem != enElem )
                {
                    write<uint32>( dataStream, static_cast<uint32>( itElem->size() ) );
                    VertexElement2Vec::const_iterator itElem2 = itElem->begin();
                    VertexElement2Vec::const_iterator enElem2 = itElem->end();

                    while( itElem2 != enElem2 )
                    {
                        write( dataStream, itElem2->mType );
                        write( dataStream, itElem2->mSemantic );
                        write( dataStream, itElem2->mInstancingStepRate );
                        ++itElem2;
                    }

                    ++itElem;
                }

                write( dataStream, itor->pso.operationType );
                write( dataStream, itor->pso.enablePrimitiveRestart );
                write( dataStream, itor->pso.sampleMask );
                write( dataStream, itor->pso.pass );

                write( dataStream, itor->macroblock.mScissorTestEnabled );
                write( dataStream, itor->macroblock.mDepthClamp );
                write( dataStream, itor->macroblock.mDepthCheck );
                write( dataStream, itor->macroblock.mDepthWrite );
                write( dataStream, itor->macroblock.mDepthFunc );
                write( dataStream, itor->macroblock.mDepthBiasConstant );
                write( dataStream, itor->macroblock.mDepthBiasSlopeScale );
                write( dataStream, itor->macroblock.mCullMode );
                write( dataStream, itor->macroblock.mPolygonMode );

                write( dataStream, itor->blendblock.mAlphaToCoverage );
                write( dataStream, itor->blendblock.mBlendChannelMask );
                write<uint8>( dataStream, itor->blendblock.mIsTransparent & 0x02u );
                write( dataStream, itor->blendblock.mSeparateBlend );
                write( dataStream, itor->blendblock.mSourceBlendFactor );
                write( dataStream, itor->blendblock.mDestBlendFactor );
                write( dataStream, itor->blendblock.mSourceBlendFactorAlpha );
                write( dataStream, itor->blendblock.mDestBlendFactorAlpha );
                write( dataStream, itor->blendblock.mBlendOperation );
                write( dataStream, itor->blendblock.mBlendOperationAlpha );

                ++itor;
            }
        }
    }
    //-----------------------------------------------------------------------------------
    // (Jahshaka) EVERY COUNT CHECKED AGAINST THE BYTES PRESENT. Upstream trusted each count and length it read: a
    // count from bytes of another form reserved from it (std::length_error, which no Ogre::Exception catch holds: a
    // crash) or looped on it, and a short read left its value uninitialised to drive the next loop. Now every read is
    // whole, every string's length fits the bytes left and every count fits them at the smallest bytes its entry takes
    // (saveTo's layout, the c_jahMin* below); anything else throws ERR_INVALIDPARAMS naming the stream, before the
    // count drives a loop or an allocation. The stream must know its size (every caller's does: a file or a memory one).
    static void jahRefuse( DataStreamPtr &dataStream, const String &what )
    {
        OGRE_EXCEPT( Exception::ERR_INVALIDPARAMS,
                     dataStream->getName() + ": " + what + " - not an Hlms disk cache this build reads",
                     "HlmsDiskCache::loadFrom" );
    }
    static size_t jahBytesLeft( DataStreamPtr &dataStream )
    {
        const size_t at = dataStream->tell(), size = dataStream->size();
        return size > at ? size - at : 0u;
    }
    static void jahReadWhole( DataStreamPtr &dataStream, void *dst, const size_t n )
    {
        if( dataStream->read( dst, n ) != n )
            jahRefuse( dataStream, "cut short" );
    }
    // THE SMALLEST BYTES EACH LISTED THING TAKES (saveTo): an IdString its hash (its debug string only adds), a String
    // its length, a RenderableCache its property count and one piece count per stage, a recipe that and one String per
    // stage, a PSO that, its pass properties' count and its vertex buffers' count.
    static const size_t c_jahMinIdString = sizeof( uint32 );
    static const size_t c_jahMinString = sizeof( uint32 );
    static const size_t c_jahMinProperty = c_jahMinIdString + sizeof( int32 );
    static const size_t c_jahMinPiece = c_jahMinIdString + c_jahMinString;
    static const size_t c_jahMinRenderableCache = sizeof( uint32 ) * ( 1u + NumShaderTypes );
    static const size_t c_jahMinSourceCode = c_jahMinRenderableCache + c_jahMinString * NumShaderTypes;
    static const size_t c_jahMinPieceFile = sizeof( uint64 ) * 2u + c_jahMinString * 2u;
    static const size_t c_jahMinPso = c_jahMinRenderableCache + sizeof( uint32 ) * 2u;
    static const size_t c_jahMinVertexBuffer = sizeof( uint32 );
    static const size_t c_jahMinVertexElement =
        sizeof( VertexElementType ) + sizeof( VertexElementSemantic ) + sizeof( uint32 );
    static uint32 jahReadCount( DataStreamPtr &dataStream, const size_t minBytesEach, const char *what )
    {
        uint32 count = 0u;
        jahReadWhole( dataStream, &count, sizeof( count ) );
        const size_t left = jahBytesLeft( dataStream );
        if( count > left / minBytesEach )
        {
            jahRefuse( dataStream, String( what ) + " count " + StringConverter::toString( count ) +
                                       " exceeds what its " + StringConverter::toString( left ) +
                                       " bytes hold" );
        }
        return count;
    }
    // (Jahshaka) EVERY ENUM AND EVERY BOOL BYTE CHECKED BEFORE USE: upstream stored each enum's raw bytes and read them
    // back unchecked, so a value no enumerator names reached the switches and tables that take it (the input layout's
    // vertex sizes, the API's blend, compare and topology translations). A value outside its enum's range, or a bool
    // byte other than 0 or 1, is refused like a count that disagrees with its bytes.
    static void jahCheckValue( DataStreamPtr &dataStream, const bool legal, const int64 value, const char *what )
    {
        if( !legal )
        {
            jahRefuse( dataStream,
                       String( what ) + " " + std::to_string( value ) + " is no value of its type" );
        }
    }
    template <typename T>
    static void jahCheckRange( DataStreamPtr &dataStream, const T value, const int64 first, const int64 last,
                               const char *what )
    {
        const int64 v = static_cast<int64>( value );
        jahCheckValue( dataStream, v >= first && v <= last, v, what );
    }
    /// An enum read as its underlying integer, checked against [first, last] before it is one.
    template <typename E>
    static E jahReadEnum( DataStreamPtr &dataStream, const int64 first, const int64 last, const char *what )
    {
        typename std::underlying_type<E>::type raw;
        jahReadWhole( dataStream, &raw, sizeof( raw ) );
        jahCheckRange( dataStream, raw, first, last, what );
        return static_cast<E>( raw );
    }
    static void jahCheckStencilOp( DataStreamPtr &dataStream, const StencilStateOp &op )
    {
        jahCheckRange( dataStream, op.stencilFailOp, SOP_KEEP, SOP_INVERT, "a stencil fail operation" );
        jahCheckRange( dataStream, op.stencilPassOp, SOP_KEEP, SOP_INVERT, "a stencil pass operation" );
        jahCheckRange( dataStream, op.stencilDepthFailOp, SOP_KEEP, SOP_INVERT,
                       "a stencil depth-fail operation" );
        jahCheckRange( dataStream, op.compareOp, CMPF_ALWAYS_FAIL, NUM_COMPARE_FUNCTIONS - 1,
                       "a stencil compare function" );
    }
    /// The pass a PSO was built for, read whole as saveTo wrote it: its enums and its stencil's enable byte.
    static void jahCheckPass( DataStreamPtr &dataStream, const HlmsPassPso &pass )
    {
        jahCheckRange( dataStream, pass.stencilParams.enabled, 0, 1, "the stencil's enable byte" );
        jahCheckStencilOp( dataStream, pass.stencilParams.stencilFront );
        jahCheckStencilOp( dataStream, pass.stencilParams.stencilBack );
        for( size_t i = 0u; i < OGRE_MAX_MULTIPLE_RENDER_TARGETS; ++i )
        {
            jahCheckRange( dataStream, pass.colourFormat[i], PFG_UNKNOWN, PFG_COUNT - 1, "a colour format" );
            jahCheckRange( dataStream, pass.resolveColourFormat[i], PFG_UNKNOWN, PFG_COUNT - 1,
                           "a resolve colour format" );
        }
        jahCheckRange( dataStream, pass.depthFormat, PFG_UNKNOWN, PFG_COUNT - 1, "the depth format" );
        jahCheckRange( dataStream, pass.sampleDescription.getMsaaPattern(), MsaaPatterns::Undefined,
                       MsaaPatterns::CenterZero, "the MSAA pattern" );
    }
    //-----------------------------------------------------------------------------------
    template <typename T>
    void read( DataStreamPtr &dataStream, T &value )
    {
        jahReadWhole( dataStream, &value, sizeof( value ) );
    }
    template <typename T>
    T read( DataStreamPtr &dataStream )
    {
        T value;
        jahReadWhole( dataStream, &value, sizeof( value ) );
        return value;
    }
    template <>
    void read<bool>( DataStreamPtr &dataStream, bool &value )
    {
        uint8 valueU8;
        jahReadWhole( dataStream, &valueU8, sizeof( valueU8 ) );
        jahCheckRange( dataStream, valueU8, 0, 1, "a bool byte" );
        value = valueU8 != 0u;
    }
    template <>
    bool read<bool>( DataStreamPtr &dataStream )
    {
        bool value;
        read( dataStream, value );
        return value;
    }
    //-----------------------------------------------------------------------------------
    void HlmsDiskCache::load( DataStreamPtr &dataStream, IdString &hashedString )
    {
        read( dataStream, hashedString.mHash );
#if OGRE_DEBUG_STR_SIZE > 0
        if( mDebugStrSize > 0 )
        {
            const uint16 strLength = read<uint16>( dataStream );
            if( strLength > jahBytesLeft( dataStream ) )
                jahRefuse( dataStream, "an IdString's debug string cut short" );
            const uint16 bytesToRead = std::min<uint16>( strLength, OGRE_DEBUG_STR_SIZE - 1u );
            jahReadWhole( dataStream, hashedString.mDebugString, bytesToRead );
            hashedString.mDebugString[bytesToRead] = '\0';  // Force the string to be null-terminated
            dataStream->skip( strLength - bytesToRead );
        }
#else
        if( mDebugStrSize > 0 )
        {
            const uint16 strLength = read<uint16>( dataStream );
            if( strLength > jahBytesLeft( dataStream ) )
                jahRefuse( dataStream, "an IdString's debug string cut short" );
            dataStream->skip( strLength );
        }
#endif
    }
    //-----------------------------------------------------------------------------------
    void HlmsDiskCache::load( DataStreamPtr &dataStream, String &string )
    {
        const uint32 stringLength = read<uint32>( dataStream );
        if( stringLength > jahBytesLeft( dataStream ) )
        {
            jahRefuse( dataStream, "a string's length " + StringConverter::toString( stringLength ) +
                                       " exceeds the " +
                                       StringConverter::toString( jahBytesLeft( dataStream ) ) +
                                       " bytes left" );
        }
        string.resize( stringLength );
        if( stringLength > 0u )
            jahReadWhole( dataStream, &string[0], string.size() );
    }
    //-----------------------------------------------------------------------------------
    void HlmsDiskCache::load( DataStreamPtr &dataStream, HlmsPropertyVec &properties )
    {
        uint32 numEntries = jahReadCount( dataStream, c_jahMinProperty, "a property list's" );
        properties.clear();
        properties.reserve( numEntries );

        for( size_t j = 0; j < numEntries; ++j )
        {
            IdString keyName;
            int32 value;
            load( dataStream, keyName );
            read( dataStream, value );
            properties.push_back( HlmsProperty( keyName, value ) );
        }
    }
    //-----------------------------------------------------------------------------------
    void HlmsDiskCache::load( DataStreamPtr &dataStream, Hlms::RenderableCache &renderableCache )
    {
        // Load the properties
        load( dataStream, renderableCache.setProperties );

        // Load the pieces
        for( size_t i = 0; i < NumShaderTypes; ++i )
        {
            uint32 numEntries = jahReadCount( dataStream, c_jahMinPiece, "a stage's piece" );
            // renderableCache.pieces[i].reserve( numEntries );
            renderableCache.pieces[i].clear();

            for( size_t j = 0; j < numEntries; ++j )
            {
                IdString key;
                String valueStr;
                load( dataStream, key );
                load( dataStream, valueStr );
                renderableCache.pieces[i][key] = valueStr;
            }
        }
    }
    //-----------------------------------------------------------------------------------
    void HlmsDiskCache::loadFrom( DataStreamPtr &dataStream )
    {
        LogManager::getSingleton().logMessage( "Loading HlmsDiskCache from " + dataStream->getName() );

        clearCache();

        const uint16 version = read<uint16>( dataStream );
        if( version != c_hlmsDiskCacheVersion )
        {
            LogManager::getSingleton().logMessage( "HlmsDiskCache: Version mismatch. Not loading." );
            return;
        }

        mDebugStrSize = read<uint16>( dataStream );
#if OGRE_DEBUG_STR_SIZE > 0
        if( OGRE_DEBUG_STR_SIZE != mDebugStrSize )
        {
            LogManager::getSingleton().logMessage(
                "HlmsDiskCache: This cache was built with a OGRE_DEBUG_STR_SIZE (IdString) of " +
                StringConverter::toString( mDebugStrSize ) + ". It cannot be used. Not loading." );
            return;
        }
#endif

        {
            const uint16 hashBitSize = read<uint16>( dataStream );
            if( hashBitSize != OGRE_HASH_BITS )
            {
                LogManager::getSingleton().logMessage(
                    "HlmsDiskCache: This cache was built with a OGRE_HASH_BITS (IdString) of " +
                    StringConverter::toString( hashBitSize ) + ". It cannot be used. Not loading." );
                return;
            }
        }

        read( dataStream, mCache.templateHash );
        read( dataStream, mCache.type );
        jahCheckRange( dataStream, mCache.type, HLMS_LOW_LEVEL, HLMS_MAX - 1, "the Hlms type" );
        load( dataStream, mShaderProfile );

        read<uint16>( dataStream, mNativeShadingLangVer );
        read<uint8>( dataStream, mPrecisionMode );
        jahCheckRange( dataStream, mPrecisionMode, Hlms::PrecisionFull32, Hlms::PrecisionRelaxed,
                       "the precision mode" );
        read<bool>( dataStream, mFastShaderBuildHack );

        {
            // Load datablock's custom pieces
            // (Those that came from files. The ones from memory cannot be cached).
            const uint32 numPieceFiles = jahReadCount( dataStream, c_jahMinPieceFile, "the piece files'" );
            mCache.datablockCustomPieceFiles.reserve( numPieceFiles );
            for( size_t i = 0u; i < numPieceFiles; ++i )
            {
                DatablockCustomPiecesCache datablockPiece;
                read( dataStream, datablockPiece.sourceCodeHash );
                load( dataStream, datablockPiece.filename );
                load( dataStream, datablockPiece.resourceGroup );
                mCache.datablockCustomPieceFiles.emplace_back( datablockPiece );
            }
        }

        {
            // Load shaders
            uint32 numEntries = jahReadCount( dataStream, c_jahMinSourceCode, "the recipes'" );
            mCache.sourceCode.reserve( numEntries );

            SourceCode sourceCode;
            for( size_t i = 0; i < numEntries; ++i )
            {
                load( dataStream, sourceCode.mergedCache );
                for( size_t j = 0; j < NumShaderTypes; ++j )
                    load( dataStream, sourceCode.sourceFile[j] );
                mCache.sourceCode.push_back( sourceCode );
            }
        }

        {
            // Load PSOs
            const uint32 numEntries = jahReadCount( dataStream, c_jahMinPso, "the PSOs'" );
            mCache.pso.reserve( numEntries );

            Pso pso;
            for( size_t i = 0; i < numEntries; ++i )
            {
                load( dataStream, pso.renderableCache );
                load( dataStream, pso.passProperties );

                const uint32 numVertexElements =
                    jahReadCount( dataStream, c_jahMinVertexBuffer, "a PSO's vertex buffers'" );
                pso.pso.vertexElements.reserve( numVertexElements );

                for( size_t j = 0; j < numVertexElements; ++j )
                {
                    pso.pso.vertexElements.push_back( VertexElement2Vec() );
                    VertexElement2Vec &vertexElements = pso.pso.vertexElements.back();

                    const uint32 numVertexElements2 =
                        jahReadCount( dataStream, c_jahMinVertexElement, "a vertex buffer's element" );
                    vertexElements.reserve( numVertexElements2 );

                    for( size_t k = 0; k < numVertexElements2; ++k )
                    {
                        // (Jahshaka) 5 and 7 are the retired VET_SHORT1 / VET_SHORT3: no enumerator names them
                        const VertexElementType type = jahReadEnum<VertexElementType>(
                            dataStream, VET_FLOAT1, VET_HALF4, "a vertex element's type" );
                        jahCheckValue( dataStream, type != 5 && type != 7, type, "a vertex element's type" );
                        const VertexElementSemantic semantic = jahReadEnum<VertexElementSemantic>(
                            dataStream, VES_POSITION, VES_COUNT, "a vertex element's semantic" );
                        uint32 instancingStepRate = read<uint32>( dataStream );
                        vertexElements.push_back( VertexElement2( type, semantic ) );
                        vertexElements.back().mInstancingStepRate = instancingStepRate;
                    }
                }

                // (Jahshaka) a topology is a base list/strip/fan/patch (1-38), its adjacency bit only on a line or
                // triangle list or strip (2-5)
                pso.pso.operationType = jahReadEnum<OperationType>( dataStream, OT_POINT_LIST,
                                                                    OT_TRIANGLE_STRIP_ADJ, "the operation type" );
                {
                    const int64 base = pso.pso.operationType & ~int64( OT_DETAIL_ADJACENCY_BIT );
                    const bool adjacent = ( pso.pso.operationType & OT_DETAIL_ADJACENCY_BIT ) != 0;
                    jahCheckValue( dataStream,
                                   base >= OT_POINT_LIST && base <= OT_PATCH_32_CONTROL_POINT &&
                                       ( !adjacent || ( base >= OT_LINE_LIST && base <= OT_TRIANGLE_STRIP ) ),
                                   pso.pso.operationType, "the operation type" );
                }
                read( dataStream, pso.pso.enablePrimitiveRestart );
                read( dataStream, pso.pso.sampleMask );
                read( dataStream, pso.pso.pass );
                jahCheckPass( dataStream, pso.pso.pass );

                read( dataStream, pso.macroblock.mScissorTestEnabled );
                read( dataStream, pso.macroblock.mDepthClamp );
                read( dataStream, pso.macroblock.mDepthCheck );
                read( dataStream, pso.macroblock.mDepthWrite );
                pso.macroblock.mDepthFunc = jahReadEnum<CompareFunction>(
                    dataStream, CMPF_ALWAYS_FAIL, NUM_COMPARE_FUNCTIONS - 1, "the depth function" );
                read( dataStream, pso.macroblock.mDepthBiasConstant );
                read( dataStream, pso.macroblock.mDepthBiasSlopeScale );
                pso.macroblock.mCullMode =
                    jahReadEnum<CullingMode>( dataStream, CULL_NONE, CULL_ANTICLOCKWISE, "the culling mode" );
                pso.macroblock.mPolygonMode =
                    jahReadEnum<PolygonMode>( dataStream, PM_POINTS, PM_SOLID, "the polygon mode" );

                read( dataStream, pso.blendblock.mAlphaToCoverage );
                jahCheckRange( dataStream, pso.blendblock.mAlphaToCoverage, HlmsBlendblock::A2cDisabled,
                               HlmsBlendblock::A2cEnabledMsaaOnly, "the alpha-to-coverage setting" );
                read( dataStream, pso.blendblock.mBlendChannelMask );
                read( dataStream, pso.blendblock.mIsTransparent );
                read( dataStream, pso.blendblock.mSeparateBlend );
                pso.blendblock.mSourceBlendFactor = jahReadEnum<SceneBlendFactor>(
                    dataStream, SBF_ONE, SBF_ONE_MINUS_SOURCE_ALPHA, "the source blend factor" );
                pso.blendblock.mDestBlendFactor = jahReadEnum<SceneBlendFactor>(
                    dataStream, SBF_ONE, SBF_ONE_MINUS_SOURCE_ALPHA, "the destination blend factor" );
                pso.blendblock.mSourceBlendFactorAlpha = jahReadEnum<SceneBlendFactor>(
                    dataStream, SBF_ONE, SBF_ONE_MINUS_SOURCE_ALPHA, "the source alpha blend factor" );
                pso.blendblock.mDestBlendFactorAlpha = jahReadEnum<SceneBlendFactor>(
                    dataStream, SBF_ONE, SBF_ONE_MINUS_SOURCE_ALPHA, "the destination alpha blend factor" );
                pso.blendblock.mBlendOperation = jahReadEnum<SceneBlendOperation>(
                    dataStream, SBO_ADD, SBO_MAX, "the blend operation" );
                pso.blendblock.mBlendOperationAlpha = jahReadEnum<SceneBlendOperation>(
                    dataStream, SBO_ADD, SBO_MAX, "the alpha blend operation" );

                // We retrieve the Macroblock & Blendblock from HlmsManager and immediately remove them
                // This allows us to create a permanent pointer, while the actual internal pointer is
                // released (i.e. it becomes inactive)
                pso.pso.macroblock = mHlmsManager->getMacroblock( pso.macroblock );
                mHlmsManager->destroyMacroblock( pso.pso.macroblock );

                pso.pso.blendblock = mHlmsManager->getBlendblock( pso.blendblock );
                mHlmsManager->destroyBlendblock( pso.pso.blendblock );

                uint16 inputLayoutId =
                    mHlmsManager->_getInputLayoutId( pso.pso.vertexElements, pso.pso.operationType );

                // Reset these properties because they may be different now
                Hlms::setProperty( pso.renderableCache.setProperties, HlmsPsoProp::Macroblock,
                                   pso.pso.macroblock->mLifetimeId );
                Hlms::setProperty( pso.renderableCache.setProperties, HlmsPsoProp::Blendblock,
                                   pso.pso.blendblock->mLifetimeId );
                Hlms::setProperty( pso.renderableCache.setProperties, HlmsPsoProp::InputLayoutId,
                                   inputLayoutId );

                mCache.pso.push_back( pso );
            }
        }
    }
}  // namespace Ogre
