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

#include "OgreGpuProgramManager.h"

#include "OgreHighLevelGpuProgramManager.h"
#include "OgreRenderSystem.h"
#include "OgreRoot.h"
#include "OgreStringConverter.h"

#include "Hash/MurmurHash3.h"

#if OGRE_ARCH_TYPE == OGRE_ARCHITECTURE_32
#    define OGRE_HASH128_FUNC MurmurHash3_x86_128
#else
#    define OGRE_HASH128_FUNC MurmurHash3_x64_128
#endif

namespace Ogre
{
    /// (Jahshaka, the use defect) this thread's JahReplayScope depth: a replay's finds and adds mark no use
    static thread_local int sJahReplayDepth = 0;
    GpuProgramManager::JahReplayScope::JahReplayScope() { ++sJahReplayDepth; }
    GpuProgramManager::JahReplayScope::~JahReplayScope() { --sJahReplayDepth; }
    //-----------------------------------------------------------------------
    template <>
    GpuProgramManager *Singleton<GpuProgramManager>::msSingleton = 0;
    GpuProgramManager *GpuProgramManager::getSingletonPtr() { return msSingleton; }
    GpuProgramManager &GpuProgramManager::getSingleton()
    {
        assert( msSingleton );
        return ( *msSingleton );
    }
    //-----------------------------------------------------------------------
    GpuProgramPtr GpuProgramManager::getByName( const String &name, bool preferHighLevelPrograms )
    {
        return std::static_pointer_cast<GpuProgram>(
            getResourceByName( name, preferHighLevelPrograms ) );
    }
    //---------------------------------------------------------------------------
    GpuProgramManager::GpuProgramManager()
    {
        // Loading order
        mLoadOrder = 50.0f;
        // Resource type
        mResourceType = "GpuProgram";
        mSaveMicrocodesToCache = false;
        mCacheDirty = false;

        // subclasses should register with resource group manager
    }
    //---------------------------------------------------------------------------
    GpuProgramManager::~GpuProgramManager()
    {
        // subclasses should unregister with resource group manager
    }
    //---------------------------------------------------------------------------
    GpuProgramPtr GpuProgramManager::load( const String &name, const String &groupName,
                                           const String &filename, GpuProgramType gptype,
                                           const String &syntaxCode )
    {
        GpuProgramPtr prg;
        {
            OGRE_LOCK_AUTO_MUTEX;
            prg = getByName( name );
            if( !prg )
            {
                prg = createProgram( name, groupName, filename, gptype, syntaxCode );
            }
        }
        prg->load();
        return prg;
    }
    //---------------------------------------------------------------------------
    GpuProgramPtr GpuProgramManager::loadFromString( const String &name, const String &groupName,
                                                     const String &code, GpuProgramType gptype,
                                                     const String &syntaxCode )
    {
        GpuProgramPtr prg;
        {
            OGRE_LOCK_AUTO_MUTEX;
            prg = getByName( name );
            if( !prg )
            {
                prg = createProgramFromString( name, groupName, code, gptype, syntaxCode );
            }
        }
        prg->load();
        return prg;
    }
    //---------------------------------------------------------------------------
    ResourcePtr GpuProgramManager::create( const String &name, const String &group,
                                           GpuProgramType gptype, const String &syntaxCode,
                                           bool isManual, ManualResourceLoader *loader )
    {
        // Call creation implementation
        ResourcePtr ret = ResourcePtr(
            createImpl( name, getNextHandle(), group, isManual, loader, gptype, syntaxCode ) );

        addImpl( ret );
        // Tell resource group manager
        ResourceGroupManager::getSingleton()._notifyResourceCreated( ret );
        return ret;
    }
    //---------------------------------------------------------------------------
    GpuProgramPtr GpuProgramManager::createProgram( const String &name, const String &groupName,
                                                    const String &filename, GpuProgramType gptype,
                                                    const String &syntaxCode )
    {
        GpuProgramPtr prg =
            std::static_pointer_cast<GpuProgram>( create( name, groupName, gptype, syntaxCode ) );
        // Set all prarmeters (create does not set, just determines factory)
        prg->setType( gptype );
        prg->setSyntaxCode( syntaxCode );
        prg->setSourceFile( filename );
        return prg;
    }
    //---------------------------------------------------------------------------
    GpuProgramPtr GpuProgramManager::createProgramFromString( const String &name,
                                                              const String &groupName,
                                                              const String &code, GpuProgramType gptype,
                                                              const String &syntaxCode )
    {
        GpuProgramPtr prg =
            std::static_pointer_cast<GpuProgram>( create( name, groupName, gptype, syntaxCode ) );
        // Set all prarmeters (create does not set, just determines factory)
        prg->setType( gptype );
        prg->setSyntaxCode( syntaxCode );
        prg->setSource( code );
        return prg;
    }
    //---------------------------------------------------------------------------
    const GpuProgramManager::SyntaxCodes &GpuProgramManager::getSupportedSyntax() const
    {
        // Use the current render system
        RenderSystem *rs = Root::getSingleton().getRenderSystem();

        // Get the supported syntaxed from RenderSystemCapabilities
        return rs->getCapabilities()->getSupportedShaderProfiles();
    }

    //---------------------------------------------------------------------------
    bool GpuProgramManager::isSyntaxSupported( const String &syntaxCode ) const
    {
        // Use the current render system
        RenderSystem *rs = Root::getSingleton().getRenderSystem();

        // Get the supported syntax from RenderSystemCapabilities
        return rs->getCapabilities()->isShaderProfileSupported( syntaxCode );
    }
    //---------------------------------------------------------------------------
    ResourcePtr GpuProgramManager::getResourceByName( const String &name, bool preferHighLevelPrograms )
    {
        ResourcePtr ret;
        if( preferHighLevelPrograms )
        {
            ret = HighLevelGpuProgramManager::getSingleton().getResourceByName( name );
            if( ret )
                return ret;
        }
        return ResourceManager::getResourceByName( name );
    }
    //-----------------------------------------------------------------------------
    GpuProgramParametersSharedPtr GpuProgramManager::createParameters()
    {
        return GpuProgramParametersSharedPtr( OGRE_NEW GpuProgramParameters() );
    }
    //---------------------------------------------------------------------
    GpuSharedParametersPtr GpuProgramManager::createSharedParameters( const String &name )
    {
        if( mSharedParametersMap.find( name ) != mSharedParametersMap.end() )
        {
            OGRE_EXCEPT( Exception::ERR_INVALIDPARAMS,
                         "The shared parameter set '" + name + "' already exists!",
                         "GpuProgramManager::createSharedParameters" );
        }
        GpuSharedParametersPtr ret( OGRE_NEW GpuSharedParameters( name ) );
        mSharedParametersMap[name] = ret;
        return ret;
    }
    //---------------------------------------------------------------------
    GpuSharedParametersPtr GpuProgramManager::getSharedParameters( const String &name ) const
    {
        SharedParametersMap::const_iterator i = mSharedParametersMap.find( name );
        if( i == mSharedParametersMap.end() )
        {
            OGRE_EXCEPT( Exception::ERR_INVALIDPARAMS,
                         "No shared parameter set with name '" + name + "'!",
                         "GpuProgramManager::createSharedParameters" );
        }
        return i->second;
    }
    //---------------------------------------------------------------------
    const GpuProgramManager::SharedParametersMap &GpuProgramManager::getAvailableSharedParameters() const
    {
        return mSharedParametersMap;
    }
    //---------------------------------------------------------------------
    bool GpuProgramManager::getSaveMicrocodesToCache() { return mSaveMicrocodesToCache; }
    //---------------------------------------------------------------------
    bool GpuProgramManager::canGetCompiledShaderBuffer()
    {
        // Use the current render system
        RenderSystem *rs = Root::getSingleton().getRenderSystem();

        // Check if the supported
        return rs->getCapabilities()->hasCapability( RSC_CAN_GET_COMPILED_SHADER_BUFFER );
    }
    //---------------------------------------------------------------------
    void GpuProgramManager::setSaveMicrocodesToCache( const bool val )
    {
        // Check that saving shader microcode is supported
        if( !canGetCompiledShaderBuffer() )
            mSaveMicrocodesToCache = false;
        else
            mSaveMicrocodesToCache = val;
    }
    //---------------------------------------------------------------------
    bool GpuProgramManager::isCacheDirty() const { return mCacheDirty; }
    //---------------------------------------------------------------------
    GpuProgramManager::Hash GpuProgramManager::computeHashWithRenderSystemName( const String &source )
    {
        // Use the current render system
        RenderSystem *rs = Root::getSingleton().getRenderSystem();

        Hash hashVal[2];
        OGRE_HASH128_FUNC( source.c_str(), (int)source.size(), IdString::Seed, &hashVal[0] );
        OGRE_HASH128_FUNC( rs->getName().c_str(), (int)rs->getName().size(), IdString::Seed,
                           &hashVal[1] );

        Hash retVal;
        OGRE_HASH128_FUNC( hashVal, sizeof( hashVal ), IdString::Seed, &retVal );

        return retVal;
    }
    //---------------------------------------------------------------------
    bool GpuProgramManager::isMicrocodeAvailableInCache( const String &source ) const
    {
        return mMicrocodeCache.find( computeHashWithRenderSystemName( source ) ) !=
               mMicrocodeCache.end();
    }
    //---------------------------------------------------------------------
    const GpuProgramManager::Microcode &GpuProgramManager::getMicrocodeFromCache(
        const String &source ) const
    {
        return mMicrocodeCache.find( computeHashWithRenderSystemName( source ) )->second;
    }
    //---------------------------------------------------------------------
    bool GpuProgramManager::getMicrocodeFromCache( const String &source,
                                                   const Microcode **outMicrocode ) const
    {
        const GpuProgramManager::Hash hashKey = computeHashWithRenderSystemName( source );

        ScopedLock lock( mMicrocodeCacheMutex );
        MicrocodeMap ::const_iterator itor = mMicrocodeCache.find( hashKey );

        if( itor != mMicrocodeCache.end() )
        {
            *outMicrocode = &itor->second;
            if( !sJahReplayDepth )
                mJahUsedMicrocode.insert( hashKey );  // (Jahshaka) F10: used this launch (a replay's find is not)
            return true;
        }
        else
        {
            *outMicrocode = nullptr;
            return false;
        }
    }
    //---------------------------------------------------------------------
    GpuProgramManager::Microcode GpuProgramManager::createMicrocode( const uint32 size ) const
    {
        return Microcode( OGRE_NEW MemoryDataStream( size ) );
    }
    //---------------------------------------------------------------------
    void GpuProgramManager::addMicrocodeToCache( const String &source,
                                                 const GpuProgramManager::Microcode &microcode )
    {
        const Hash hashKey = computeHashWithRenderSystemName( source );

        ScopedLock lock( mMicrocodeCacheMutex );
        MicrocodeMap::iterator foundIter = mMicrocodeCache.find( hashKey );

        if( foundIter == mMicrocodeCache.end() )
        {
            mMicrocodeCache.emplace( hashKey, microcode );
        }
        else
        {
            foundIter->second = microcode;
        }
        if( !sJahReplayDepth )
            mJahUsedMicrocode.insert( hashKey );  // (Jahshaka) F10: made this launch is used (a replay's add is not)

        // if cache is modified, mark it as dirty.
        // We don't check foundIter->second == microcode
        mCacheDirty = true;
    }
    //---------------------------------------------------------------------
    void GpuProgramManager::removeMicrocodeFromCache( const String &source )
    {
        const Hash hashKey = computeHashWithRenderSystemName( source );

        ScopedLock lock( mMicrocodeCacheMutex );
        MicrocodeMap::iterator foundIter = mMicrocodeCache.find( hashKey );

        if( foundIter != mMicrocodeCache.end() )
        {
            mMicrocodeCache.erase( foundIter );
            mCacheDirty = true;
        }
    }
    //---------------------------------------------------------------------
    void GpuProgramManager::saveMicrocodeCache( DataStreamPtr stream ) const
    {
        ScopedLock lock( mMicrocodeCacheMutex );
        if( !mCacheDirty )
            return;
        saveMicrocodeCache( stream, mMicrocodeCache );
    }
    //---------------------------------------------------------------------
    void GpuProgramManager::copyMicrocodeCache( MicrocodeMap &out ) const
    {
        ScopedLock lock( mMicrocodeCacheMutex );
        out = mMicrocodeCache;
    }
    //---------------------------------------------------------------------
    void GpuProgramManager::copyMicrocodeCache( MicrocodeMap &out, HashSet &outUsed ) const
    {
        ScopedLock lock( mMicrocodeCacheMutex );
        out = mMicrocodeCache;
        outUsed = mJahUsedMicrocode;
    }
    //---------------------------------------------------------------------
    void GpuProgramManager::_jahMarkMicrocodeUsed( const GpuProgram &program )
    {
        const String &key = program._jahMicrocodeCacheKey();
        if( key.empty() )
            return;
        const Hash hashKey = computeHashWithRenderSystemName( key );  // once: at a recipe's first find
        ScopedLock lock( mMicrocodeCacheMutex );
        if( mMicrocodeCache.find( hashKey ) != mMicrocodeCache.end() )
            mJahUsedMicrocode.insert( hashKey );
    }
    //---------------------------------------------------------------------
    size_t GpuProgramManager::_jahUsedMicrocodeCount() const
    {
        ScopedLock lock( mMicrocodeCacheMutex );
        return mJahUsedMicrocode.size();
    }
    //---------------------------------------------------------------------
    void GpuProgramManager::saveMicrocodeCache( DataStreamPtr stream, const MicrocodeMap &microcodes )
    {
        if( !stream->isWriteable() )
        {
            OGRE_EXCEPT( Exception::ERR_CANNOT_WRITE_TO_FILE,
                         "Unable to write to stream " + stream->getName(),
                         "GpuProgramManager::saveMicrocodeCache" );
        }

        // write the size of the array
        uint32 sizeOfArray = static_cast<uint32>( microcodes.size() );
        stream->write( &sizeOfArray, sizeof( uint32 ) );

        // loop the array and save it
        MicrocodeMap::const_iterator iter = microcodes.begin();
        MicrocodeMap::const_iterator iterE = microcodes.end();
        for( ; iter != iterE; ++iter )
        {
            // saves the hash of the shader
            {
                Hash hash = iter->first;
                stream->write( &hash, sizeof( Hash ) );
            }
            // saves the microcode
            {
                const Microcode &microcodeOfShader = iter->second;
                uint32 microcodeLength = static_cast<uint32>( microcodeOfShader->size() );
                stream->write( &microcodeLength, sizeof( uint32 ) );
                stream->write( microcodeOfShader->getPtr(), microcodeLength );
            }
        }
    }
    //---------------------------------------------------------------------
    void GpuProgramManager::loadMicrocodeCache( DataStreamPtr stream )
    {
        // (Jahshaka) EVERY COUNT CHECKED AGAINST THE BYTES PRESENT, AND ALL OR NOTHING. Upstream trusted the entry
        // count and each length it read: a stream of another form (a zstd frame handed in as it was stored) spun ~4.3
        // billion iterations allocating from garbage - a hung boot - and a truncated one filled the map with cut
        // microcode. Now the count must fit the bytes after it at the smallest entry (a hash and a length), each length
        // the bytes left, and each read be whole; anything else throws ERR_INVALIDPARAMS naming the stream, and the map
        // is swapped in only when the whole stream read (a refused stream leaves it as it was). The stream must know its
        // size (every caller's does: a file or a memory stream).
        const auto refuse = [&stream]( const String &what ) {
            OGRE_EXCEPT( Exception::ERR_INVALIDPARAMS,
                         stream->getName() + ": " + what + " - not a microcode cache this build reads",
                         "GpuProgramManager::loadMicrocodeCache" );
        };
        const auto left = [&stream]() -> size_t {
            const size_t at = stream->tell(), size = stream->size();
            return size > at ? size - at : 0u;
        };
        const auto readWhole = [&]( void *dst, const size_t n, const char *what ) {
            if( stream->read( dst, n ) != n )
                refuse( String( what ) + " cut short" );
        };

        uint32 sizeOfArray = 0;
        readWhole( &sizeOfArray, sizeof( uint32 ), "its entry count" );
        if( sizeOfArray > left() / ( sizeof( Hash ) + sizeof( uint32 ) ) )
        {
            refuse( "its entry count " + StringConverter::toString( sizeOfArray ) + " exceeds what its " +
                    StringConverter::toString( left() ) + " bytes hold" );
        }

        MicrocodeMap loaded;
        for( uint32 i = 0; i < sizeOfArray; i++ )
        {
            Hash shaderHash;
            readWhole( &shaderHash, sizeof( Hash ), "an entry's hash" );

            uint32 microcodeLength = 0;
            readWhole( &microcodeLength, sizeof( uint32 ), "an entry's length" );
            if( microcodeLength > left() )
            {
                refuse( "entry " + StringConverter::toString( i ) + "'s length " +
                        StringConverter::toString( microcodeLength ) + " exceeds the " +
                        StringConverter::toString( left() ) + " bytes left" );
            }

            Microcode microcodeOfShader( OGRE_NEW MemoryDataStream( microcodeLength ) );
            microcodeOfShader->seek( 0 );
            readWhole( microcodeOfShader->getPtr(), microcodeLength, "an entry's microcode" );

            loaded.emplace( shaderHash, microcodeOfShader );
        }

        ScopedLock lock( mMicrocodeCacheMutex );
        mMicrocodeCache.swap( loaded );
        mJahUsedMicrocode.clear();  // (Jahshaka) F10: a loaded map is unused until hit

        // if cache is not modified, mark it as clean.
        mCacheDirty = false;
    }
    //---------------------------------------------------------------------
    void GpuProgramManager::clearMicrocodeCache()
    {
        ScopedLock lock( mMicrocodeCacheMutex );
        mMicrocodeCache.clear();
        mJahUsedMicrocode.clear();
        mCacheDirty = false;
    }
    //---------------------------------------------------------------------

}  // namespace Ogre

#undef OGRE_HASH128_FUNC
