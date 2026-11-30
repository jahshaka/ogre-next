/*
-----------------------------------------------------------------------------
This source file is part of OGRE-Next
(Object-oriented Graphics Rendering Engine)
For the latest info, see http://www.ogre3d.org

Copyright (c) 2000-present Torus Knot Software Ltd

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

#include "OgreVulkanRenderSystem.h"

#include <chrono>

#include "Hash/MurmurHash3.h"

#include "OgreVulkanAsyncComputeQueue.h"

#include "OgreRenderPassDescriptor.h"
#include "OgreVulkanCache.h"
#include "OgreVulkanDelayedFuncs.h"
#include "OgreVulkanDevice.h"
#include "OgreVulkanGpuProgramManager.h"
#include "OgreVulkanMappings.h"
#include "OgreVulkanProgramFactory.h"
#include "OgreVulkanRenderPassDescriptor.h"
#include "OgreVulkanResourceTransition.h"
#include "OgreVulkanRootLayout.h"
#include "OgreVulkanSupport.h"
#include "OgreVulkanTextureGpuManager.h"
#include "OgreVulkanTextureGpuWindow.h"
#include "OgreVulkanUtils.h"
#include "OgreVulkanWindow.h"
#include "Vao/OgreVulkanVaoManager.h"

#include "OgreDefaultHardwareBufferManager.h"
#include "Vao/OgreVertexArrayObject.h"

#include "CommandBuffer/OgreCbDrawCall.h"
#include "Compositor/OgreCompositorManager2.h"

#include "OgreVulkanHlmsPso.h"
#include "Vao/OgreIndirectBufferPacked.h"
#include "Vao/OgreVulkanBufferInterface.h"
#include "Vao/OgreVulkanConstBufferPacked.h"
#include "Vao/OgreVulkanStagingBuffer.h"
#include "Vao/OgreVulkanTexBufferPacked.h"

#include "OgreVulkanHardwareBufferManager.h"
#include "OgreVulkanHardwareIndexBuffer.h"
#include "OgreVulkanHardwareVertexBuffer.h"

#include "OgreVulkanDescriptorSets.h"

#include "OgreVulkanHardwareIndexBuffer.h"
#include "OgreVulkanHardwareVertexBuffer.h"
#include "OgreVulkanTextureGpu.h"
#include "Vao/OgreVulkanUavBufferPacked.h"

#include "OgreDepthBuffer.h"
#include "OgreMeshManager.h"
#include "OgreMeshManager2.h"
#include "OgreRoot.h"
#include "OgreTimer.h"

#ifdef OGRE_VULKAN_WINDOW_WIN32
#    include "Windowing/win32/OgreVulkanWin32Window.h"
#endif
#ifdef OGRE_VULKAN_WINDOW_XCB
#    include "Windowing/X11/OgreVulkanXcbWindow.h"
#endif
#ifdef OGRE_VULKAN_WINDOW_ANDROID
#    include "Windowing/Android/OgreVulkanAndroidWindow.h"
#endif
#ifdef OGRE_VULKAN_WINDOW_METAL
#    include "Windowing/OSX/OgreVulkanMetalWindow.h"
#endif

#include "OgrePixelFormatGpuUtils.h"

#ifdef OGRE_VULKAN_USE_SWAPPY
#    include "swappy/swappyVk.h"
#endif

#define TODO_addVpCount_to_passpso

#if OGRE_ARCH_TYPE == OGRE_ARCHITECTURE_32
#    define OGRE_HASH128_FUNC MurmurHash3_x86_128
#else
#    define OGRE_HASH128_FUNC MurmurHash3_x64_128
#endif

namespace Ogre
{
    /*static bool checkLayers( const FastArray<layer_properties> &layer_props,
                             const FastArray<const char *> &layer_names )
    {
        uint32_t check_count = layer_names.size();
        uint32_t layer_count = layer_props.size();
        for( uint32_t i = 0; i < check_count; i++ )
        {
            VkBool32 found = 0;
            for( uint32_t j = 0; j < layer_count; j++ )
            {
                if( !strcmp( layer_names[i], layer_props[j].properties.layerName ) )
                {
                    found = 1;
                }
            }
            if( !found )
            {
                std::cout << "Cannot find layer: " << layer_names[i] << std::endl;
                return 0;
            }
        }
        return 1;
    }*/
    VKAPI_ATTR VkBool32 VKAPI_CALL dbgFunc( VkFlags msgFlags, VkDebugReportObjectTypeEXT objType,
                                            uint64_t srcObject, size_t location, int32_t msgCode,
                                            const char *pLayerPrefix, const char *pMsg, void *pUserData )
    {
        VulkanRenderSystem *renderSystem = static_cast<VulkanRenderSystem *>( pUserData );

#if OGRE_PLATFORM == OGRE_PLATFORM_WIN32
        if( renderSystem->getActiveVulkanPhysicalDevice().driverID == 23 /* VK_DRIVER_ID_MESA_DOZEN */
            && ( msgFlags & VK_DEBUG_REPORT_ERROR_BIT_EXT ) )
        {
            // According to VkQueueFamilyProperties, graphics and compute capable queues must be declared
            // with a minImageTransferGranularity of (1,1,1). Currently, dozen is hardcoded to a value of
            // (0,0,0). https://gitlab.freedesktop.org/mesa/mesa/-/issues/10617
            static String ignoredFalsePositiveErrors[] = {
                "Validation Error: [ VUID-vkCmdCopyImage-srcOffset-01783 ]",
                "Validation Error: [ VUID-vkCmdCopyImage-dstOffset-01784 ]",
                "Validation Error: [ VUID-vkCmdCopyBufferToImage-imageOffset-07738 ]"
            };
            for( auto &err : ignoredFalsePositiveErrors )
                if( 0 == strncmp( pMsg, err.c_str(), err.size() ) )
                    return false;
        }
#endif

        // clang-format off
        char *message = (char *)malloc(strlen(pMsg) + 100);

        assert(message);

        if (msgFlags & VK_DEBUG_REPORT_INFORMATION_BIT_EXT) {
            sprintf(message, "INFORMATION: [%s] Code %d : %s", pLayerPrefix, msgCode, pMsg);
        } else if (msgFlags & VK_DEBUG_REPORT_WARNING_BIT_EXT) {
            sprintf(message, "WARNING: [%s] Code %d : %s", pLayerPrefix, msgCode, pMsg);
        } else if (msgFlags & VK_DEBUG_REPORT_PERFORMANCE_WARNING_BIT_EXT) {
            sprintf(message, "PERFORMANCE WARNING: [%s] Code %d : %s", pLayerPrefix, msgCode, pMsg);
        } else if (msgFlags & VK_DEBUG_REPORT_ERROR_BIT_EXT) {
            sprintf(message, "ERROR: [%s] Code %d : %s", pLayerPrefix, msgCode, pMsg);
            renderSystem->debugCallback();
        } else if (msgFlags & VK_DEBUG_REPORT_DEBUG_BIT_EXT) {
            sprintf(message, "DEBUG: [%s] Code %d : %s", pLayerPrefix, msgCode, pMsg);
        } else {
            sprintf(message, "INFORMATION: [%s] Code %d : %s", pLayerPrefix, msgCode, pMsg);
        }

        LogManager::getSingleton().logMessage( message,
            msgFlags & VK_DEBUG_REPORT_ERROR_BIT_EXT ? LML_CRITICAL : LML_NORMAL );

        free(message);

        // clang-format on

        /*
         * false indicates that layer should not bail-out of an
         * API call that had validation failures. This may mean that the
         * app dies inside the driver due to invalid parameter(s).
         * That's what would happen without validation layers, so we'll
         * keep that behavior here.
         */
        return false;
        // return true;
    }
    //-------------------------------------------------------------------------
    void onVulkanFailure( VulkanDevice *device, int result, const char *desc, const char *src,
                          const char *file, long line )
    {
        VkResult vkResult = (VkResult)result;
        // Jahshaka: ONLY VK_ERROR_DEVICE_LOST latches the device as lost. Upstream (dc15628b21,
        // "somewhat similar to ID3D11Device::GetDeviceRemovedReason()") latched
        // VK_ERROR_OUT_OF_HOST_MEMORY and VK_ERROR_OUT_OF_DEVICE_MEMORY here too, from EVERY
        // checkVkResult. Vulkan defines both as runtime errors of the one command that returned
        // them (spec "Return Codes"); the logical device stays valid, and only
        // VK_ERROR_DEVICE_LOST says it is gone. Latching an allocation failure
        // (a 64 MB VBO/texture pool in VulkanVaoManager::allocateVbo on a busy card) made the
        // render system veto every later frame and the host end the process over a device that
        // was fine. The OOM still THROWS, exactly as before - the caller sees the failure.
        // The one OOM that IS unrecoverable in Ogre's own bookkeeping is a failed
        // vkQueueSubmit (the batch and its fence are already retired); VulkanQueue latches that
        // one itself, whatever its result.
        if( device != nullptr && device->mDeviceLostReason == VK_SUCCESS &&
            vkResult == VK_ERROR_DEVICE_LOST )
        {
            device->mDeviceLostReason = vkResult;
        }

        const String fullDesc = desc + ( "\nVkResult = " + vkResultToString( vkResult ) );
        // Counted, never latched (VulkanDevice::mOutOfMemoryFailures).
        if( device != nullptr &&
            ( vkResult == VK_ERROR_OUT_OF_HOST_MEMORY || vkResult == VK_ERROR_OUT_OF_DEVICE_MEMORY ) )
        {
            device->_notifyOutOfMemory( fullDesc );
        }

        ExceptionFactory::throwException( Exception::ERR_RENDERINGAPI_ERROR, vkResult, fullDesc, src,
                                          file, line );
    }
    //-------------------------------------------------------------------------
    VulkanRenderSystem::VulkanRenderSystem( const NameValuePairList *options ) :
        RenderSystem(),
        mInitialized( false ),
#ifdef OGRE_VULKAN_USE_SWAPPY
        mSwappyFramePacing( true ),
#endif
        mHardwareBufferManager( 0 ),
        mIndirectBuffer( 0 ),
        mShaderManager( 0 ),
        mVulkanProgramFactory0( 0 ),
        mVulkanProgramFactory1( 0 ),
        mVulkanProgramFactory2( 0 ),
        mVulkanProgramFactory3( 0 ),
        mActiveDevice( {} ),
        mFirstUnflushedAutoParamsBuffer( 0 ),
        mAutoParamsBufferIdx( 0 ),
        mCurrentAutoParamsBufferPtr( 0 ),
        mCurrentAutoParamsBufferSpaceLeft( 0 ),
        mDevice( 0 ),
#ifdef JAH_GPU_TIMESTAMPS
        mJahPoolIdx( 0u ),
        mJahNextQuery( 0u ),
        mJahOverflowed( 0u ),
        mJahOverflowedLastFrame( 0u ),
        mJahTimestampPeriodNs( 0.0f ),
        mJahTimestampBase( 0u ),
        mJahTimestampBased( false ),
        mJahGpuProfiling( false ),
#endif
        mCache( 0 ),
        mPso( 0 ),
        mComputePso( 0 ),
        mStencilRefValue( 0u ),
        mStencilEnabled( false ),
        mTableDirty( false ),
        mComputeTableDirty( false ),
        mDummyBuffer( 0 ),
        mDummyTexBuffer( 0 ),
        mDummyTextureView( 0 ),
        mDummySampler( 0 ),
        mEntriesToFlush( 0u ),
        mVpChanged( false ),
        mInterruptedRenderCommandEncoder( false ),
        mValidationError( false )
    {
        memset( &mGlobalTable, 0, sizeof( mGlobalTable ) );
        mGlobalTable.reset();

        memset( &mComputeTable, 0, sizeof( mComputeTable ) );
        mComputeTable.reset();

        for( size_t i = 0u; i < NUM_BIND_TEXTURES; ++i )
        {
            mGlobalTable.textures[i].imageLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
            mComputeTable.textures[i].imageLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
        }

        mInvertedClipSpaceY = true;

        VulkanExternalInstance *externalInstance = nullptr;
        if( options )
        {
            NameValuePairList::const_iterator itOption = options->find( "external_instance" );
            if( itOption != options->end() )
                externalInstance = reinterpret_cast<VulkanExternalInstance *>(
                    StringConverter::parseSizeT( itOption->second ) );
        }

        VulkanInstance::enumerateExtensionsAndLayers( externalInstance );

#if OGRE_DEBUG_MODE >= OGRE_DEBUG_MEDIUM
        loadRenderDocApi();
#endif

        mInstance = std::make_shared<VulkanInstance>( Root::getSingleton().getAppName(),
                                                      externalInstance, dbgFunc, this );

        initConfigOptions();

        // Certain drivers (e.g. AMD) or tools did not like when we kept around Vulkan, OpenGL & D3D11
        // instances/devices/context live at the same time (i.e. like when we are probing for support),
        // therefore release VkInstance here, and recreate it later
        if( !externalInstance )
            mInstance.reset();
    }
    //-------------------------------------------------------------------------
    VulkanRenderSystem::~VulkanRenderSystem()
    {
        shutdown();

        for( auto &elem : mAvailableVulkanSupports )
            delete elem.second;

        mAvailableVulkanSupports.clear();
        mVulkanSupport = 0;
    }
    //-------------------------------------------------------------------------
    void VulkanRenderSystem::shutdown()
    {
        if( !mDevice )
            return;

        destroyVkResources0();

        {
            // Remove all windows.
            // (destroy primary window last since others may depend on it)
            Window *primary = 0;
            WindowSet::const_iterator itor = mWindows.begin();
            WindowSet::const_iterator endt = mWindows.end();

            while( itor != endt )
            {
                if( !primary && ( *itor )->isPrimary() )
                    primary = *itor;
                else
                    OGRE_DELETE *itor;

                ++itor;
            }

            OGRE_DELETE primary;
            mWindows.clear();
        }

        destroyAllRenderPassDescriptors();
        _cleanupDepthBuffers();
        OGRE_ASSERT_LOW( mSharedDepthBufferRefs.empty() &&
                         "destroyAllRenderPassDescriptors followed by _cleanupDepthBuffers should've "
                         "emptied mSharedDepthBufferRefs. Please report this bug to "
                         "https://github.com/OGRECave/ogre-next/issues/" );

        destroyVkResources1();

        OGRE_DELETE mHardwareBufferManager;
        mHardwareBufferManager = 0;

        OGRE_DELETE mCache;
        mCache = 0;

        OGRE_DELETE mShaderManager;
        mShaderManager = 0;

        OGRE_DELETE mTextureGpuManager;
        mTextureGpuManager = 0;
        OGRE_DELETE mVaoManager;
        mVaoManager = 0;

        OGRE_DELETE mVulkanProgramFactory3;  // LIFO destruction order
        mVulkanProgramFactory3 = 0;
        OGRE_DELETE mVulkanProgramFactory2;
        mVulkanProgramFactory2 = 0;
        OGRE_DELETE mVulkanProgramFactory1;
        mVulkanProgramFactory1 = 0;
        OGRE_DELETE mVulkanProgramFactory0;
        mVulkanProgramFactory0 = 0;

        delete mDevice;
        mDevice = 0;
    }
    //-------------------------------------------------------------------------
    void VulkanRenderSystem::createVkResources()
    {
        uint32 dummyData = 0u;
        mDummyBuffer = mVaoManager->createConstBuffer( 4u, BT_IMMUTABLE, &dummyData, false );
        mDummyTexBuffer =
            mVaoManager->createTexBuffer( PFG_RGBA8_UNORM, 4u, BT_IMMUTABLE, &dummyData, false );

        {
            VkImage dummyImage = static_cast<VulkanTextureGpuManager *>( mTextureGpuManager )
                                     ->getBlankTextureVulkanName( TextureTypes::Type2D );

            VkImageViewCreateInfo imageViewCi;
            makeVkStruct( imageViewCi, VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO );
            imageViewCi.image = dummyImage;
            imageViewCi.viewType = VK_IMAGE_VIEW_TYPE_2D;
            imageViewCi.format = VK_FORMAT_R8G8B8A8_UNORM;
            imageViewCi.subresourceRange.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT;
            imageViewCi.subresourceRange.levelCount = 1u;
            imageViewCi.subresourceRange.layerCount = 1u;

            VkResult result = vkCreateImageView( mDevice->mDevice, &imageViewCi, 0, &mDummyTextureView );
            checkVkResult( mDevice, result, "vkCreateImageView" );
        }

        {
            VkSamplerCreateInfo samplerDescriptor;
            makeVkStruct( samplerDescriptor, VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO );
            float maxAllowedAnisotropy = mDevice->mDeviceProperties.limits.maxSamplerAnisotropy;
            samplerDescriptor.maxAnisotropy = maxAllowedAnisotropy;
            samplerDescriptor.anisotropyEnable = VK_FALSE;
            samplerDescriptor.minLod = -std::numeric_limits<float>::max();
            samplerDescriptor.maxLod = std::numeric_limits<float>::max();
            VkResult result = vkCreateSampler( mDevice->mDevice, &samplerDescriptor, 0, &mDummySampler );
            checkVkResult( mDevice, result, "vkCreateSampler" );
        }

        resetAllBindings();
    }
    //-------------------------------------------------------------------------
    void VulkanRenderSystem::destroyVkResources0()
    {
        {
            // (Jahshaka, 7.7) THE SHARE's POOL is emptied before the device goes, and closed: a pipeline whose
            // last PSO goes after this is destroyed at once (Ogre's delayed destroy), as upstream does.
            std::lock_guard<std::mutex> lock( mJahComputeShareMutex );
            for( JahComputeShareMap::iterator e = mJahComputeShares.begin(); e != mJahComputeShares.end(); )
            {
                if( e->second.refs == 0u && e->second.pipeline && !e->second.building )
                {
                    delayed_vkDestroyPipeline( mVaoManager, mDevice->mDevice, e->second.pipeline, 0 );
                    mJahComputeShareOf.erase( e->second.pipeline );
                    e = mJahComputeShares.erase( e );
                }
                else
                    ++e;
            }
            mJahComputePooled = 0u;
            mJahComputePoolOpen = false;
        }
        for( ConstBufferPacked *constBuffer : mAutoParamsBuffer )
        {
            if( constBuffer->getMappingState() != MS_UNMAPPED )
                constBuffer->unmap( UO_UNMAP_ALL );
            mVaoManager->destroyConstBuffer( constBuffer );
        }
        mAutoParamsBuffer.clear();
        mFirstUnflushedAutoParamsBuffer = 0u;
        mAutoParamsBufferIdx = 0u;
        mCurrentAutoParamsBufferPtr = 0;
        mCurrentAutoParamsBufferSpaceLeft = 0;

        mDevice->stallIgnoringDeviceLost();
    }
    //-------------------------------------------------------------------------
    void VulkanRenderSystem::destroyVkResources1()
    {
        if( mDummySampler )
        {
            vkDestroySampler( mDevice->mDevice, mDummySampler, 0 );
            mDummySampler = 0;
        }

        if( mDummyTextureView )
        {
            vkDestroyImageView( mDevice->mDevice, mDummyTextureView, 0 );
            mDummyTextureView = 0;
        }

        if( mDummyTexBuffer )
        {
            mVaoManager->destroyTexBuffer( mDummyTexBuffer );
            mDummyTexBuffer = 0;
        }

        if( mDummyBuffer )
        {
            mVaoManager->destroyConstBuffer( mDummyBuffer );
            mDummyBuffer = 0;
        }
    }
    //-------------------------------------------------------------------------
    const String &VulkanRenderSystem::getName() const
    {
        static String strName( "Vulkan Rendering Subsystem" );
        return strName;
    }
    //-------------------------------------------------------------------------
    const String &VulkanRenderSystem::getFriendlyName() const
    {
        static String strName( "Vulkan_RS" );
        return strName;
    }
    //-------------------------------------------------------------------------
    void VulkanRenderSystem::initConfigOptions()
    {
        const int numVulkanSupports = Ogre::getNumVulkanSupports();
        for( int i = 0; i < numVulkanSupports; ++i )
        {
            VulkanSupport *vulkanSupport = Ogre::getVulkanSupport( i );
            mAvailableVulkanSupports[vulkanSupport->getInterfaceName()] = vulkanSupport;
        }

#ifdef OGRE_VULKAN_WINDOW_WIN32
        if( VulkanInstance::hasExtension( VulkanWin32Window::getRequiredExtensionName() ) )
            mAvailableVulkanSupports["win32"]->setSupported();
#endif
#ifdef OGRE_VULKAN_WINDOW_XCB
        if( VulkanInstance::hasExtension( VulkanXcbWindow::getRequiredExtensionName() ) )
            mAvailableVulkanSupports["xcb"]->setSupported();
#endif
#ifdef OGRE_VULKAN_WINDOW_ANDROID
        if( VulkanInstance::hasExtension( VulkanAndroidWindow::getRequiredExtensionName() ) )
            mAvailableVulkanSupports["android"]->setSupported();
#endif
#ifdef OGRE_VULKAN_WINDOW_METAL
        if( VulkanInstance::hasExtension( VulkanMetalWindow::getRequiredExtensionName() ) )
            mAvailableVulkanSupports["metal"]->setSupported();
#endif

        if( mInstance->mVkInstanceIsExternal )
        {
#ifndef OGRE_VULKAN_WINDOW_NULL
            VulkanSupport *vulkanSupport = new VulkanSupport();
            vulkanSupport->setSupported();
            mAvailableVulkanSupports[vulkanSupport->getInterfaceName()] = vulkanSupport;
            mVulkanSupport = vulkanSupport;
#endif
        }
        else
        {
#ifdef OGRE_VULKAN_WINDOW_NULL
            mAvailableVulkanSupports["null"]->setSupported();
#endif

            bool bAnySupported = false;
            for( auto &elem : mAvailableVulkanSupports )
            {
                if( elem.second->isSupported() )
                {
                    bAnySupported = true;
                    continue;
                }
                LogManager::getSingleton().logMessage(
                    "WARNING: Vulkan support for " + elem.second->getInterfaceNameStr() + " not found.",
                    LML_CRITICAL );
            }
            if( !bAnySupported )
            {
                OGRE_EXCEPT( Exception::ERR_RENDERINGAPI_ERROR,
                             "Vulkan layer loaded but instance is uncapable of drawing to the screen! "
                             "Cannot continue.",
                             "VulkanRenderSystem::initConfigOptions" );
            }
        }

        for( auto &elem : mAvailableVulkanSupports )
            elem.second->addConfig( this );

        const ConfigOptionMap &configOptions =
            mAvailableVulkanSupports.begin()->second->getConfigOptions( this );
        ConfigOptionMap::const_iterator itInterface = configOptions.find( "Interface" );
        if( itInterface != configOptions.end() )
        {
            const IdString defaultInterface = itInterface->second.currentValue;
            mVulkanSupport = mAvailableVulkanSupports.find( defaultInterface )->second;
        }
        else
        {
            LogManager::getSingleton().logMessage(
                "ERROR: Could NOT find default Interface in Vulkan RenderSystem. Build setting "
                "misconfiguration!?",
                LML_CRITICAL );
            mVulkanSupport = mAvailableVulkanSupports.begin()->second;
        }
    }
    //-------------------------------------------------------------------------
    ConfigOptionMap &VulkanRenderSystem::getConfigOptions()
    {
        return mVulkanSupport->getConfigOptions( this );
    }
    //-------------------------------------------------------------------------
    void VulkanRenderSystem::setConfigOption( const String &name, const String &value )
    {
        if( name == "Interface" )
        {
            std::map<IdString, VulkanSupport *>::const_iterator itor =
                mAvailableVulkanSupports.find( value );
            if( itor != mAvailableVulkanSupports.end() )
            {
                mVulkanSupport = itor->second;
                mVulkanSupport->setConfigOption( name, value );
            }
            else
            {
                OGRE_EXCEPT( Exception::ERR_INVALIDPARAMS, "Option named '" + name + "' does not exist.",
                             "VulkanRenderSystem::setConfigOption" );
            }
        }
        else
        {
            mVulkanSupport->setConfigOption( name, value );
        }
    }
    //-------------------------------------------------------------------------
    const char *VulkanRenderSystem::getPriorityConfigOption( size_t ) const { return "Device"; }
    //-------------------------------------------------------------------------
    size_t VulkanRenderSystem::getNumPriorityConfigOptions() const { return 1u; }
    //-------------------------------------------------------------------------
    bool VulkanRenderSystem::supportsMultithreadedShaderCompilation() const
    {
#ifndef OGRE_SHADER_THREADING_BACKWARDS_COMPATIBLE_API
        return true;
#else
#    ifdef OGRE_SHADER_THREADING_USE_TLS
        return true;
#    else
        return false;
#    endif
#endif
    }
    //-------------------------------------------------------------------------
    void VulkanRenderSystem::loadPipelineCache( DataStreamPtr stream )
    {
#ifdef OGRE_VK_WORKAROUND_BROKEN_VKPIPELINECACHE
        if( Workarounds::mBrokenVkPipelineCache )
            return;
#endif
        if( stream && stream->size() > sizeof( PipelineCachePrefixHeader ) )
        {
            std::vector<unsigned char> buf;  // PipelineCachePrefixHeader + payload
            buf.resize( stream->size() );
            stream->read( buf.data(), buf.size() );

            // validate blob
            VkResult result = VK_ERROR_FORMAT_NOT_SUPPORTED;
            auto &hdr = *(PipelineCachePrefixHeader *)buf.data();
            if( hdr.magic == ( 'V' | ( 'K' << 8 ) | ( 'P' << 16 ) | ( 'C' << 24 ) ) &&
                hdr.dataSize == buf.size() - sizeof( PipelineCachePrefixHeader ) &&
                hdr.vendorID == mDevice->mDeviceProperties.vendorID &&
                hdr.deviceID == mDevice->mDeviceProperties.deviceID &&
                hdr.driverVersion == mDevice->mDeviceProperties.driverVersion &&
                hdr.driverABI == sizeof( void * ) &&
                0 == memcmp( hdr.uuid, mDevice->mDeviceProperties.pipelineCacheUUID, VK_UUID_SIZE ) )
            {
                auto dataHash = hdr.dataHash;
                hdr.dataHash = 0;
                uint64 hashResult[2] = {};
                OGRE_HASH128_FUNC( buf.data(), (int)buf.size(), IdString::Seed, hashResult );
                if( dataHash == hashResult[0] )
                    result = VK_SUCCESS;
            }

            if( result != VK_SUCCESS )
                LogManager::getSingleton().logMessage( "Vulkan: Pipeline cache outdated, not loaded." );
            else
            {
                VkPipelineCacheCreateInfo pipelineCacheCreateInfo;
                makeVkStruct( pipelineCacheCreateInfo, VK_STRUCTURE_TYPE_PIPELINE_CACHE_CREATE_INFO );
                pipelineCacheCreateInfo.initialDataSize =
                    buf.size() - sizeof( PipelineCachePrefixHeader );
                pipelineCacheCreateInfo.pInitialData = buf.data() + sizeof( PipelineCachePrefixHeader );
                // (Jahshaka, FRAME-MONITOR-DOOR-1) FLAGS 0 — NEVER EXTERNALLY SYNCHRONIZED, and the documented thread-safety
                // of savePipelineCache rests on it: the host's disk-cache writer reads this cache while the render thread
                // and the compile workers create pipelines with it, legal because vkGetPipelineCacheData's pipelineCache
                // carries no externsync in vk.xml and vkCreate*Pipelines' is externsync only for a cache created with
                // VK_PIPELINE_CACHE_CREATE_EXTERNALLY_SYNCHRONIZED_BIT. Keep the flags 0.

                VkPipelineCache pipelineCache{};
                result = vkCreatePipelineCache( mDevice->mDevice, &pipelineCacheCreateInfo, nullptr,
                                                &pipelineCache );
                if( VK_SUCCESS == result && pipelineCache != 0 )
                {
                    std::swap( mDevice->mPipelineCache, pipelineCache );
                    LogManager::getSingleton().logMessage( "Vulkan: Pipeline cache loaded, " +
                                                           StringConverter::toString( buf.size() ) +
                                                           " bytes." );
                }
                else
                {
                    LogManager::getSingleton().logMessage(
                        "Vulkan: Pipeline cache loading failed. VkResult = " +
                        vkResultToString( result ) );
                }
                if( pipelineCache != 0 )
                    vkDestroyPipelineCache( mDevice->mDevice, pipelineCache, nullptr );
            }
        }
    }
    //-------------------------------------------------------------------------
    // (Jahshaka, FRAME-MONITOR-DOOR-1) THREAD-SAFE OFF THE RENDER THREAD: the host's disk-cache writer calls this while
    // frames draw. vkGetPipelineCacheData's pipelineCache has NO externsync in vk.xml (the driver synchronises the
    // cache internally), both creates pass flags 0 — never VK_PIPELINE_CACHE_CREATE_EXTERNALLY_SYNCHRONIZED_BIT (the
    // comment at each says the thread-safety rests on it) — and this reads nothing of the render system but the device's two handles and the log. The
    // device outliving the call is the CALLER's (Jahshaka: the writer is flushed before the device dies). The
    // "fragile close to PSO creation" note below stays the caller's policy: a settled burst.
    void VulkanRenderSystem::savePipelineCache( DataStreamPtr stream ) const
    {
#ifdef OGRE_VK_WORKAROUND_BROKEN_VKPIPELINECACHE
        if( Workarounds::mBrokenVkPipelineCache )
            return;
#endif

        OGRE_STATIC_ASSERT( sizeof( PipelineCachePrefixHeader ) == 48 );
        if( mDevice->mPipelineCache )
        {
            size_t size{};
            VkResult result =
                vkGetPipelineCacheData( mDevice->mDevice, mDevice->mPipelineCache, &size, nullptr );
            if( result == VK_SUCCESS && size > 0 && size <= 0x7FFFFFFF )
            {
                int attempts = 0;
                std::vector<unsigned char> buf;  // PipelineCachePrefixHeader + payload
                do
                {
                    buf.resize( sizeof( PipelineCachePrefixHeader ) + size );
                    const size_t oldSize = size;
                    result = vkGetPipelineCacheData( mDevice->mDevice, mDevice->mPipelineCache, &size,
                                                     buf.data() + sizeof( PipelineCachePrefixHeader ) );

                    if( result == VK_INCOMPLETE )
                    {
                        LogManager::getSingleton().logMessage(
                            "VulkanRenderSystem::savePipelineCache: Driver returned unexpected "
                            "VK_INCOMPLETE. Retrying... (capacity = " +
                                StringConverter::toString( oldSize ) +
                                " data_written = " + StringConverter::toString( size ) + ")",
                            LML_CRITICAL );

                        // We can end up here if we (or the driver?) were still compiling in parallel.
                        // "size" contains the data that was just written. We need to know how much
                        // data to write instead or else we'll get stuck in an infinite loop.
                        //
                        // Additionally, Qualcomm driver 512.415.0.0 is known to get permanently stuck
                        // in VK_INCOMPLETE if we call vkGetPipelineCacheData too close to the last PSO
                        // creation.
                        result = vkGetPipelineCacheData( mDevice->mDevice, mDevice->mPipelineCache,
                                                         &size, nullptr );
                        if( result == VK_SUCCESS && size > 0u )
                        {
                            // Set to VK_INCOMPLETE so we can loop again.
                            result = VK_INCOMPLETE;

                            if( oldSize == size )
                            {
                                // Qualcomm driver 512.415.0.0 can hit this.
                                LogManager::getSingleton().logMessage(
                                    "VulkanRenderSystem::savePipelineCache: Buggy implementation. "
                                    "Aborting.",
                                    LML_CRITICAL );
                                result = VK_ERROR_UNKNOWN;
                            }

                            ++attempts;
                            if( attempts > 5 )
                            {
                                // Give up. Consider the driver to either be broken or stuck.
                                result = VK_ERROR_UNKNOWN;
                                LogManager::getSingleton().logMessage(
                                    "VulkanRenderSystem::savePipelineCache: Driver returned unexpected "
                                    "VK_INCOMPLETE too many times. Aborting.",
                                    LML_CRITICAL );
                            }
                            else if( attempts > 1 )
                            {
                                // After the 2nd attempt, give some time for threads to catch up.
                                // Not too much time or else we'll get ANRs on Android.
                                Threads::Sleep( 5 );
                            }
                        }
                        else
                        {
                            LogManager::getSingleton().logMessage(
                                "VulkanRenderSystem::savePipelineCache: Driver returned unexpected "
                                "VK_INCOMPLETE and then failure. Aborting.",
                                LML_CRITICAL );

                            // Failure? That's weird. Make sure we get out of the
                            // loop AND we don't save this weird cache to disk.
                            if( result == VK_INCOMPLETE || size == 0u )
                                result = VK_ERROR_UNKNOWN;
                        }
                    }
                } while( result == VK_INCOMPLETE );

                if( result == VK_SUCCESS && size > 0 && size <= 0x7FFFFFFF )
                {
                    if( sizeof( PipelineCachePrefixHeader ) + size < buf.size() )
                        buf.resize( sizeof( PipelineCachePrefixHeader ) + size );

                    auto &hdr = *(PipelineCachePrefixHeader *)buf.data();
                    hdr.magic = 'V' | ( 'K' << 8 ) | ( 'P' << 16 ) | ( 'C' << 24 );
                    hdr.dataSize = (uint32_t)size;
                    hdr.dataHash = 0;
                    hdr.vendorID = mDevice->mDeviceProperties.vendorID;
                    hdr.deviceID = mDevice->mDeviceProperties.deviceID;
                    hdr.driverVersion = mDevice->mDeviceProperties.driverVersion;
                    hdr.driverABI = sizeof( void * );
                    memcpy( hdr.uuid, mDevice->mDeviceProperties.pipelineCacheUUID, VK_UUID_SIZE );
                    OGRE_STATIC_ASSERT( VK_UUID_SIZE == 16 );

                    uint64 hashResult[2] = {};
                    OGRE_HASH128_FUNC( buf.data(), (int)buf.size(), IdString::Seed, hashResult );
                    hdr.dataHash = hashResult[0];

                    stream->write( buf.data(), buf.size() );
                    LogManager::getSingleton().logMessage( "Vulkan: Pipeline cache saved, " +
                                                           StringConverter::toString( buf.size() ) +
                                                           " bytes." );
                }
            }
            if( result != VK_SUCCESS )
            {
                LogManager::getSingleton().logMessage( "Vulkan: Pipeline cache not saved. VkResult = " +
                                                       vkResultToString( result ) );
            }
        }
    }
    //-------------------------------------------------------------------------
    String VulkanRenderSystem::validateConfigOptions()
    {
        return mVulkanSupport->validateConfigOptions();
    }
    //-------------------------------------------------------------------------
    void VulkanRenderSystem::debugCallback() { mValidationError = true; }
    //-------------------------------------------------------------------------
    HardwareOcclusionQuery *VulkanRenderSystem::createHardwareOcclusionQuery()
    {
        return 0;  // TODO
    }
    //-------------------------------------------------------------------------
    RenderSystemCapabilities *VulkanRenderSystem::createRenderSystemCapabilities() const
    {
        RenderSystemCapabilities *rsc = new RenderSystemCapabilities();
        rsc->setRenderSystemName( getName() );

        // We would like to save the device properties for the device capabilities limits.
        // These limits are needed for buffers' binding alignments.
        const VkPhysicalDeviceProperties &properties = mDevice->mDeviceProperties;

        LogManager::getSingleton().logMessage(
            "Vulkan: API Version: " +
            StringConverter::toString( VK_VERSION_MAJOR( properties.apiVersion ) ) + "." +
            StringConverter::toString( VK_VERSION_MINOR( properties.apiVersion ) ) + "." +
            StringConverter::toString( VK_VERSION_PATCH( properties.apiVersion ) ) + " (" +
            StringConverter::toString( properties.apiVersion, 0, ' ', std::ios::hex ) + ")" );
        LogManager::getSingleton().logMessage(
            "Vulkan: Driver Version (raw): " +
            StringConverter::toString( properties.driverVersion, 0, ' ', std::ios::hex ) );
        LogManager::getSingleton().logMessage(
            "Vulkan: Vendor ID: " +
            StringConverter::toString( properties.vendorID, 0, ' ', std::ios::hex ) );
        LogManager::getSingleton().logMessage(
            "Vulkan: Device ID: " +
            StringConverter::toString( properties.deviceID, 0, ' ', std::ios::hex ) );

        rsc->setDeviceName( properties.deviceName );
        rsc->setDeviceId( properties.deviceID );

        switch( properties.vendorID )
        {
        case 0x10DE:
        {
            rsc->setVendor( GPU_NVIDIA );
            // 10 bits = major version (up to r1023)
            // 8 bits = minor version (up to 255)
            // 8 bits = secondary branch version/build version (up to 255)
            // 6 bits = tertiary branch/build version (up to 63)

            DriverVersion driverVersion;
            driverVersion.major = ( properties.driverVersion >> 22u ) & 0x3ff;
            driverVersion.minor = ( properties.driverVersion >> 14u ) & 0x0ff;
            driverVersion.release = ( properties.driverVersion >> 6u ) & 0x0ff;
            driverVersion.build = ( properties.driverVersion ) & 0x003f;
            rsc->setDriverVersion( driverVersion );
        }
        break;
        case 0x1002:
            rsc->setVendor( GPU_AMD );
            break;
        case 0x8086:
            rsc->setVendor( GPU_INTEL );
            break;
        case 0x13B5:
            rsc->setVendor( GPU_ARM );  // Mali
            break;
        case 0x5143:
            rsc->setVendor( GPU_QUALCOMM );
            break;
        case 0x1010:
            rsc->setVendor( GPU_IMGTEC );  // PowerVR
            break;
        case 0x144D:
            rsc->setVendor( GPU_SAMSUNG );  // Samsung Xclipse
            break;
        }

        if( rsc->getVendor() != GPU_NVIDIA )
        {
            // Generic version routine that matches SaschaWillems's VulkanCapsViewer
            DriverVersion driverVersion;
            driverVersion.major = ( properties.driverVersion >> 22u ) & 0x3ff;
            driverVersion.minor = ( properties.driverVersion >> 12u ) & 0x3ff;
            driverVersion.release = ( properties.driverVersion ) & 0xfff;
            driverVersion.build = 0;
            rsc->setDriverVersion( driverVersion );
        }

        if( mDevice->mDeviceFeatures.imageCubeArray )
            rsc->setCapability( RSC_TEXTURE_CUBE_MAP_ARRAY );

        if( mDevice->hasDeviceExtension( VK_EXT_SHADER_VIEWPORT_INDEX_LAYER_EXTENSION_NAME ) )
            rsc->setCapability( RSC_VP_AND_RT_ARRAY_INDEX_FROM_ANY_SHADER );

        if( mDevice->mDeviceExtraFeatures.multiview )
        {
            rsc->setCapability( RSC_MULTIVIEW );
            // A view mask is a uint32 and a view is a bit: never more than 32 views.
            rsc->setMaxMultiviewViews( static_cast<uint8>(
                std::min<uint32>( mDevice->mDeviceExtraFeatures.maxMultiviewViewCount, 32u ) ) );
        }

        rsc->setCapability( RSC_SHADER_RELAXED_FLOAT );

        if( mDevice->mDeviceExtraFeatures.shaderFloat16 &&
            mDevice->mDeviceExtraFeatures.storageInputOutput16 )
        {
            rsc->setCapability( RSC_SHADER_FLOAT16 );
        }

        if( mDevice->mDeviceFeatures.depthClamp )
            rsc->setCapability( RSC_DEPTH_CLAMP );

        {
            VkFormatProperties props;

            vkGetPhysicalDeviceFormatProperties( mDevice->mPhysicalDevice,
                                                 VulkanMappings::get( PFG_BC1_UNORM ), &props );
            if( props.optimalTilingFeatures & VK_FORMAT_FEATURE_SAMPLED_IMAGE_BIT )
                rsc->setCapability( RSC_TEXTURE_COMPRESSION_DXT );

            vkGetPhysicalDeviceFormatProperties( mDevice->mPhysicalDevice,
                                                 VulkanMappings::get( PFG_BC4_UNORM ), &props );
            if( props.optimalTilingFeatures & VK_FORMAT_FEATURE_SAMPLED_IMAGE_BIT )
                rsc->setCapability( RSC_TEXTURE_COMPRESSION_BC4_BC5 );

            vkGetPhysicalDeviceFormatProperties( mDevice->mPhysicalDevice,
                                                 VulkanMappings::get( PFG_BC6H_UF16 ), &props );
            if( props.optimalTilingFeatures & VK_FORMAT_FEATURE_SAMPLED_IMAGE_BIT )
                rsc->setCapability( RSC_TEXTURE_COMPRESSION_BC6H_BC7 );

            // Vulkan doesn't allow supporting ETC1 without ETC2
            vkGetPhysicalDeviceFormatProperties( mDevice->mPhysicalDevice,
                                                 VulkanMappings::get( PFG_ETC2_RGB8_UNORM ), &props );
            if( props.optimalTilingFeatures & VK_FORMAT_FEATURE_SAMPLED_IMAGE_BIT )
            {
                rsc->setCapability( RSC_TEXTURE_COMPRESSION_ETC1 );
                rsc->setCapability( RSC_TEXTURE_COMPRESSION_ETC2 );
            }

            vkGetPhysicalDeviceFormatProperties(
                mDevice->mPhysicalDevice, VulkanMappings::get( PFG_ASTC_RGBA_UNORM_4X4_LDR ), &props );
            if( props.optimalTilingFeatures & VK_FORMAT_FEATURE_SAMPLED_IMAGE_BIT )
                rsc->setCapability( RSC_TEXTURE_COMPRESSION_ASTC );
        }

        const VkPhysicalDeviceLimits &deviceLimits = mDevice->mDeviceProperties.limits;
        rsc->setMaximumResolutions( std::min( deviceLimits.maxImageDimension2D, 16384u ),
                                    std::min( deviceLimits.maxImageDimension3D, 4096u ),
                                    std::min( deviceLimits.maxImageDimensionCube, 16384u ) );
        rsc->setMaxThreadsPerThreadgroupAxis( deviceLimits.maxComputeWorkGroupSize );
        rsc->setMaxThreadsPerThreadgroup( deviceLimits.maxComputeWorkGroupInvocations );

        if( mDevice->mDeviceFeatures.samplerAnisotropy && deviceLimits.maxSamplerAnisotropy > 1u )
        {
            rsc->setCapability( RSC_ANISOTROPY );
            rsc->setMaxSupportedAnisotropy( deviceLimits.maxSamplerAnisotropy );
        }

        {
            uint32 numTexturesInTextureDescriptor[NumShaderTypes + 1];
            for( size_t i = 0u; i < NumShaderTypes + 1; ++i )
                numTexturesInTextureDescriptor[i] = deviceLimits.maxPerStageDescriptorSampledImages;
            rsc->setNumTexturesInTextureDescriptor( numTexturesInTextureDescriptor );
        }

        rsc->setCapability( RSC_STORE_AND_MULTISAMPLE_RESOLVE );
        rsc->setCapability( RSC_TEXTURE_GATHER );

        rsc->setCapability( RSC_COMPUTE_PROGRAM );
        rsc->setCapability( RSC_UAV );
        rsc->setCapability( RSC_TYPED_UAV_LOADS );
        rsc->setCapability( RSC_EXPLICIT_FSAA_RESOLVE );
        rsc->setCapability( RSC_TEXTURE_1D );

        rsc->setCapability( RSC_HWSTENCIL );
        rsc->setStencilBufferBitDepth( 8 );
        rsc->setNumTextureUnits( NUM_BIND_TEXTURES );
        rsc->setCapability( RSC_AUTOMIPMAP );
        rsc->setCapability( RSC_BLENDING );
        rsc->setCapability( RSC_DOT3 );
        rsc->setCapability( RSC_CUBEMAPPING );
        rsc->setCapability( RSC_TEXTURE_COMPRESSION );
        rsc->setCapability( RSC_VBO );
        // VK_INDEX_TYPE_UINT32 is always supported with range at least 2^24-1
        // and even 2^32-1 if mDevice->mDeviceFeatures.fullDrawIndexUint32
        rsc->setCapability( RSC_32BIT_INDEX );
        rsc->setCapability( RSC_TWO_SIDED_STENCIL );
        rsc->setCapability( RSC_STENCIL_WRAP );
        if( mDevice->mDeviceFeatures.shaderClipDistance )
            rsc->setCapability( RSC_USER_CLIP_PLANES );
        rsc->setCapability( RSC_VERTEX_FORMAT_UBYTE4 );
        rsc->setCapability( RSC_INFINITE_FAR_PLANE );
        rsc->setCapability( RSC_TEXTURE_3D );
        rsc->setCapability( RSC_NON_POWER_OF_2_TEXTURES );
        rsc->setNonPOW2TexturesLimited( false );
        rsc->setCapability( RSC_HWRENDER_TO_TEXTURE );
        rsc->setCapability( RSC_TEXTURE_FLOAT );
        rsc->setCapability( RSC_POINT_SPRITES );
        rsc->setCapability( RSC_POINT_EXTENDED_PARAMETERS );
        rsc->setCapability( RSC_TEXTURE_2D_ARRAY );
        rsc->setCapability( RSC_CONST_BUFFER_SLOTS_IN_SHADER );
        rsc->setCapability( RSC_SEPARATE_SAMPLERS_FROM_TEXTURES );
        rsc->setCapability( RSC_ALPHA_TO_COVERAGE );
        rsc->setCapability( RSC_HW_GAMMA );
        rsc->setCapability( RSC_VERTEX_BUFFER_INSTANCE_DATA );
        // We don't support PSO nor VkShaderModule caches yet, but we do have SPIR-V caches.
        rsc->setCapability( RSC_CAN_GET_COMPILED_SHADER_BUFFER );
        rsc->setCapability( RSC_EXPLICIT_API );
        rsc->setMaxPointSize( 256 );

        // check memory properties to determine, if we can use UMA and/or TBDR optimizations
        const VkPhysicalDeviceMemoryProperties &memoryProperties = mDevice->mDeviceMemoryProperties;
        if( mDevice->mDeviceProperties.deviceType == VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU ||
            mDevice->mDeviceProperties.deviceType == VK_PHYSICAL_DEVICE_TYPE_CPU )
        {
            for( uint32_t typeIndex = 0; typeIndex < memoryProperties.memoryTypeCount; ++typeIndex )
            {
                const VkMemoryType &memoryType = memoryProperties.memoryTypes[typeIndex];
                if( ( memoryType.propertyFlags & VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT ) != 0 &&
                    ( memoryType.propertyFlags & VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT ) != 0 &&
                    ( memoryType.propertyFlags & VK_MEMORY_PROPERTY_HOST_COHERENT_BIT ) != 0 )
                {
                    rsc->setCapability( RSC_UMA );
                }

                // VK_MEMORY_PROPERTY_LAZILY_ALLOCATED_BIT is a prerequisite for TBDR, and is probably
                // a good heuristic that TBDR mode of buffers clearing is supported efficiently,
                // i.e. RSC_IS_TILER.
                if( ( memoryType.propertyFlags & VK_MEMORY_PROPERTY_LAZILY_ALLOCATED_BIT ) != 0 )
                {
                    rsc->setCapability( RSC_IS_TILER );
                    rsc->setCapability( RSC_TILER_CAN_CLEAR_STENCIL_REGION );
                }
            }
        }

        rsc->setVertexProgramConstantFloatCount( 256u );
        rsc->setVertexProgramConstantIntCount( 256u );
        rsc->setVertexProgramConstantBoolCount( 256u );
        rsc->setGeometryProgramConstantFloatCount( 256u );
        rsc->setGeometryProgramConstantIntCount( 256u );
        rsc->setGeometryProgramConstantBoolCount( 256u );
        rsc->setFragmentProgramConstantFloatCount( 256u );
        rsc->setFragmentProgramConstantIntCount( 256u );
        rsc->setFragmentProgramConstantBoolCount( 256u );
        rsc->setTessellationHullProgramConstantFloatCount( 256u );
        rsc->setTessellationHullProgramConstantIntCount( 256u );
        rsc->setTessellationHullProgramConstantBoolCount( 256u );
        rsc->setTessellationDomainProgramConstantFloatCount( 256u );
        rsc->setTessellationDomainProgramConstantIntCount( 256u );
        rsc->setTessellationDomainProgramConstantBoolCount( 256u );
        rsc->setComputeProgramConstantFloatCount( 256u );
        rsc->setComputeProgramConstantIntCount( 256u );
        rsc->setComputeProgramConstantBoolCount( 256u );

        rsc->addShaderProfile( "hlslvk" );
        rsc->addShaderProfile( "hlsl" );
        rsc->addShaderProfile( "glslvk" );
        rsc->addShaderProfile( "glsl" );

        // Turnip is the Mesa driver.
        // These workarounds are for the proprietary driver.
        if( rsc->getVendor() == GPU_QUALCOMM && rsc->getDeviceName().find( "Turnip" ) == String::npos )
        {
#ifdef OGRE_VK_WORKAROUND_BAD_3D_BLIT
            Workarounds::mBad3DBlit = true;
#endif
#ifdef OGRE_VK_WORKAROUND_ADRENO_D32_FLOAT
            Workarounds::mAdrenoD32FloatBug = false;
            if( !rsc->getDriverVersion().hasMinVersion( 512, 415 ) )
                Workarounds::mAdrenoD32FloatBug = true;
#endif
#ifdef OGRE_VK_WORKAROUND_ADRENO_5XX_6XX_MINCAPS
            Workarounds::mAdreno5xx6xxMinCaps = false;

            const uint32 c_adreno5xx6xxDeviceIds[] = {
                0x4010800,  // 418
                0x4030002,  // 430

                0x5000400,  // 504
                0x5000500,  // 505
                0x5000600,  // 506
                0x5000800,  // 508
                0x5000900,  // 509
                0x5010000,  // 510
                0x5010200,  // 512
                0x5030002,  // 530
                0x5040001,  // 540

                0x6010000,  // 610
                0x6010001,  // 610.1
                0x6010200,  // 612
                0x6010201,  // 612.1
                0x6010501,  // 615
                0x6010600,  // 616
                0x6010800,  // 618
                0x6010900,  // 619
                0x6010901,  // 619.1
                0x6010902,  // 619.2
                0x6020001,  // 620
                0x6030001,  // 630
                0x6040001,  // 640
                0x6050002,  // 650
                // 0x6060001 // 660 (doesn't need workaround)
            };

            const size_t numDevIds =
                sizeof( c_adreno5xx6xxDeviceIds ) / sizeof( c_adreno5xx6xxDeviceIds[0] );
            for( size_t i = 0u; i < numDevIds; ++i )
            {
                if( properties.deviceID == c_adreno5xx6xxDeviceIds[i] )
                {
                    Workarounds::mAdreno5xx6xxMinCaps = true;
                    break;
                }
            }
#endif
        }

        return rsc;
    }
    //-------------------------------------------------------------------------
    void VulkanRenderSystem::setSwappyFramePacing( bool bEnable, Window *callingWindow )
    {
#ifdef OGRE_VULKAN_USE_SWAPPY
        const bool bChanged = mSwappyFramePacing != bEnable;
        mSwappyFramePacing = bEnable;

        if( bChanged )
        {
            for( Window *window : mWindows )
            {
                if( window != callingWindow )
                {
                    OGRE_ASSERT_HIGH( dynamic_cast<VulkanAndroidWindow *>( window ) );
                    static_cast<VulkanAndroidWindow *>( window )->_notifySwappyToggled();
                }
            }
        }
#endif
    }
    //-------------------------------------------------------------------------
    bool VulkanRenderSystem::getSwappyFramePacing() const
    {
#ifdef OGRE_VULKAN_USE_SWAPPY
        return mSwappyFramePacing;
#else
        return false;
#endif
    }
    //-------------------------------------------------------------------------
    void VulkanRenderSystem::resetAllBindings()
    {
        OGRE_ASSERT_HIGH( dynamic_cast<VulkanConstBufferPacked *>( mDummyBuffer ) );
        VulkanConstBufferPacked *constBuffer = static_cast<VulkanConstBufferPacked *>( mDummyBuffer );

        VkDescriptorBufferInfo dummyBufferInfo;
        constBuffer->getBufferInfo( dummyBufferInfo );

        for( size_t i = 0u; i < NumShaderTypes + 1u; ++i )
        {
            mGlobalTable.paramsBuffer[i] = dummyBufferInfo;
            mComputeTable.paramsBuffer[i] = dummyBufferInfo;
        }

        for( size_t i = 0u; i < NUM_BIND_CONST_BUFFERS; ++i )
        {
            mGlobalTable.constBuffers[i] = dummyBufferInfo;
            mComputeTable.constBuffers[i] = dummyBufferInfo;
        }

        for( size_t i = 0u; i < NUM_BIND_READONLY_BUFFERS; ++i )
            mGlobalTable.readOnlyBuffers[i] = dummyBufferInfo;

        // Compute (mComputeTable) only uses baked descriptors for Textures and TexBuffers
        // hence no need to clean the emulated bindings
        OGRE_ASSERT_HIGH( dynamic_cast<VulkanTexBufferPacked *>( mDummyTexBuffer ) );
        VulkanTexBufferPacked *texBuffer = static_cast<VulkanTexBufferPacked *>( mDummyTexBuffer );

        VkBufferView texBufferView = texBuffer->_bindBufferCommon( 0u, 0u );
        for( size_t i = 0u; i < NUM_BIND_TEX_BUFFERS; ++i )
            mGlobalTable.texBuffers[i] = texBufferView;

        for( size_t i = 0u; i < NUM_BIND_TEXTURES; ++i )
        {
            mGlobalTable.textures[i].imageView = mDummyTextureView;
            mGlobalTable.textures[i].imageLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
        }

        for( size_t i = 0u; i < NUM_BIND_SAMPLERS; ++i )
            mGlobalTable.samplers[i].sampler = mDummySampler;

        for( size_t i = 0u; i < BakedDescriptorSets::NumBakedDescriptorSets; ++i )
        {
            mGlobalTable.bakedDescriptorSets[i] = 0;
            mComputeTable.bakedDescriptorSets[i] = 0;
        }

        mGlobalTable.setAllDirty();
        mComputeTable.setAllDirty();
        mTableDirty = true;
        mComputeTableDirty = true;
        mPso = 0;
    }
    //-------------------------------------------------------------------------
    void VulkanRenderSystem::reinitialise()
    {
        this->shutdown();
        this->_initialise( true );
    }
    //-------------------------------------------------------------------------
    Window *VulkanRenderSystem::_initialise( bool autoCreateWindow, const String &windowTitle )
    {
        Window *autoWindow = 0;
        if( autoCreateWindow )
        {
            NameValuePairList miscParams;

            bool bFullscreen = false;
            uint32 w = 800, h = 600;

            const ConfigOptionMap &options = mVulkanSupport->getConfigOptions( this );
            ConfigOptionMap::const_iterator opt;
            ConfigOptionMap::const_iterator end = options.end();

            if( ( opt = options.find( "Full Screen" ) ) != end )
                bFullscreen = ( opt->second.currentValue == "Yes" );
            if( ( opt = options.find( "Video Mode" ) ) != end )
            {
                String val = opt->second.currentValue;
                String::size_type pos = val.find( 'x' );

                if( pos != String::npos )
                {
                    w = StringConverter::parseUnsignedInt( val.substr( 0, pos ) );
                    h = StringConverter::parseUnsignedInt( val.substr( pos + 1 ) );
                }
            }
            if( ( opt = options.find( "FSAA" ) ) != end )
                miscParams["FSAA"] = opt->second.currentValue;
            if( ( opt = options.find( "VSync" ) ) != end )
                miscParams["vsync"] = opt->second.currentValue;
            if( ( opt = options.find( "sRGB Gamma Conversion" ) ) != end )
                miscParams["gamma"] = opt->second.currentValue;
            if( ( opt = options.find( "VSync Method" ) ) != end )
                miscParams["vsync_method"] = opt->second.currentValue;

            autoWindow = _createRenderWindow( windowTitle, w, h, bFullscreen, &miscParams );
        }
        RenderSystem::_initialise( autoCreateWindow, windowTitle );

        return autoWindow;
    }
    //-------------------------------------------------------------------------
    Window *VulkanRenderSystem::_createRenderWindow( const String &name, uint32 width, uint32 height,
                                                     bool fullScreen,
                                                     const NameValuePairList *miscParams )
    {
        String windowType;
        if( miscParams )
        {
            // Get variable-length params
            NameValuePairList::const_iterator opt = miscParams->find( "windowType" );
            if( opt != miscParams->end() )
                windowType = opt->second;
        }

        VulkanWindow *win = nullptr;
        if( windowType == "null" || mVulkanSupport->getInterfaceName() == "null" )
        {
            win = OGRE_NEW VulkanWindowNull( name, width, height, fullScreen );
        }
        else
        {
            // Dispatch on the SELECTED interface, not on what was compiled in: with
            // two non-null backends built the old #ifdef stack ran them all, so the
            // last one won and every earlier OGRE_NEW leaked.
            const IdString interfaceName = mVulkanSupport->getInterfaceName();
            (void)interfaceName;
#ifdef OGRE_VULKAN_WINDOW_WIN32
            if( interfaceName == "win32" )
                win = OGRE_NEW VulkanWin32Window( name, width, height, fullScreen );
#endif
#ifdef OGRE_VULKAN_WINDOW_XCB
            if( interfaceName == "xcb" )
                win = OGRE_NEW VulkanXcbWindow( name, width, height, fullScreen );
#endif
#ifdef OGRE_VULKAN_WINDOW_ANDROID
            if( interfaceName == "android" )
                win = OGRE_NEW VulkanAndroidWindow( name, width, height, fullScreen );
#endif
#ifdef OGRE_VULKAN_WINDOW_METAL
            if( interfaceName == "metal" )
                win = OGRE_NEW VulkanMetalWindow( name, width, height, fullScreen );
#endif
            if( !win )
            {
                OGRE_EXCEPT( Exception::ERR_RENDERINGAPI_ERROR,
                             "No Vulkan window backend for interface '" +
                                 mVulkanSupport->getInterfaceNameStr() +
                                 "' was compiled in. Check the OGRE_VULKAN_WINDOW_* build "
                                 "settings.",
                             "VulkanRenderSystem::_createRenderWindow" );
            }
        }
        mWindows.insert( win );

        if( !mInitialized )
        {
            VulkanExternalDevice *externalDevice = 0;
            if( miscParams )
            {
                NameValuePairList::const_iterator itOption = miscParams->find( "reverse_depth" );
                if( itOption != miscParams->end() )
                    mReverseDepth = StringConverter::parseBool( itOption->second, true );

                itOption = miscParams->find( "external_device" );
                if( itOption != miscParams->end() )
                {
                    externalDevice = reinterpret_cast<VulkanExternalDevice *>(
                        StringConverter::parseUnsignedLong( itOption->second ) );
                }
            }

            mNativeShadingLanguageVersion = 450;

            if( !mInstance )
            {
                mInstance = std::make_shared<VulkanInstance>( Root::getSingleton().getAppName(), nullptr,
                                                              dbgFunc, this );
            }

            mActiveDevice = externalDevice
                                ? VulkanPhysicalDevice( { externalDevice->physicalDevice,
                                                          { 0ul, 0ul },
                                                          VK_DRIVER_ID_MAX_ENUM,
                                                          0u,
                                                          "[OgreNext] External Device" } )
                                : *mInstance->findByName( mVulkanSupport->getSelectedDeviceName() );

            mDevice = new VulkanDevice( this );
            VulkanVaoManager *vaoManager = OGRE_NEW VulkanVaoManager( mDevice, this, miscParams );
            mVaoManager = vaoManager;
            mDevice->mVaoManager = vaoManager;

            mDevice->setPhysicalDevice( mInstance, mActiveDevice, externalDevice );

            mRealCapabilities = createRenderSystemCapabilities();
            mCurrentCapabilities = mRealCapabilities;

            vaoManager->createVkResources();

            initialiseFromRenderSystemCapabilities( mCurrentCapabilities, 0 );

            mHardwareBufferManager = OGRE_NEW v1::VulkanHardwareBufferManager( mDevice, mVaoManager );

            FastArray<PixelFormatGpu> depthFormatCandidates( 5u );
            if( DepthBuffer::AvailableDepthFormats & DepthBuffer::DFM_S8 )
            {
                if( DepthBuffer::AvailableDepthFormats & DepthBuffer::DFM_D32 )
                    depthFormatCandidates.push_back( PFG_D32_FLOAT_S8X24_UINT );
                if( DepthBuffer::AvailableDepthFormats & DepthBuffer::DFM_D24 )
                    depthFormatCandidates.push_back( PFG_D24_UNORM_S8_UINT );
                if( DepthBuffer::AvailableDepthFormats & DepthBuffer::DFM_D32 )
                    depthFormatCandidates.push_back( PFG_D32_FLOAT );
                if( DepthBuffer::AvailableDepthFormats & DepthBuffer::DFM_D24 )
                    depthFormatCandidates.push_back( PFG_D24_UNORM );
                if( DepthBuffer::AvailableDepthFormats & DepthBuffer::DFM_D16 )
                    depthFormatCandidates.push_back( PFG_D16_UNORM );
            }
            else
            {
                if( DepthBuffer::AvailableDepthFormats & DepthBuffer::DFM_D32 )
                    depthFormatCandidates.push_back( PFG_D32_FLOAT );
                if( DepthBuffer::AvailableDepthFormats & DepthBuffer::DFM_D32 )
                    depthFormatCandidates.push_back( PFG_D32_FLOAT_S8X24_UINT );
                if( DepthBuffer::AvailableDepthFormats & DepthBuffer::DFM_D24 )
                    depthFormatCandidates.push_back( PFG_D24_UNORM );
                if( DepthBuffer::AvailableDepthFormats & DepthBuffer::DFM_D24 )
                    depthFormatCandidates.push_back( PFG_D24_UNORM_S8_UINT );
                if( DepthBuffer::AvailableDepthFormats & DepthBuffer::DFM_D16 )
                    depthFormatCandidates.push_back( PFG_D16_UNORM );
            }

            if( !depthFormatCandidates.empty() )
            {
                DepthBuffer::DefaultDepthBufferFormat = findSupportedFormat(
                    mDevice->mPhysicalDevice, depthFormatCandidates, VK_IMAGE_TILING_OPTIMAL,
                    VK_FORMAT_FEATURE_DEPTH_STENCIL_ATTACHMENT_BIT );
            }
            else
            {
                DepthBuffer::DefaultDepthBufferFormat = PFG_NULL;
            }

            bool bCanRestrictImageViewUsage =
                mDevice->hasDeviceExtension( VK_KHR_MAINTENANCE2_EXTENSION_NAME );

            if( !bCanRestrictImageViewUsage )
            {
                LogManager::getSingleton().logMessage(
                    "WARNING: " VK_KHR_MAINTENANCE2_EXTENSION_NAME
                    " not present. We may have to force the driver to do UAV + SRGB operations "
                    "the GPU should support, but it's not guaranteed to work" );
            }

            VulkanTextureGpuManager *textureGpuManager = OGRE_NEW VulkanTextureGpuManager(
                vaoManager, this, mDevice, bCanRestrictImageViewUsage );
            mTextureGpuManager = textureGpuManager;
            {
                ConfigOptionMap::const_iterator it = getConfigOptions().find( "Allow Memoryless RTT" );
                if( it != getConfigOptions().end() )
                {
                    mTextureGpuManager->setAllowMemoryless(
                        StringConverter::parseBool( it->second.currentValue, true ) );
                }
            }

            createVkResources();

            String workaroundsStr;
            Workarounds::dump( workaroundsStr );
            if( !workaroundsStr.empty() )
            {
                workaroundsStr = "Workarounds applied:" + workaroundsStr;
                LogManager::getSingleton().logMessage( workaroundsStr );
            }

            mInitialized = true;
        }

        win->_setDevice( mDevice );
        win->_initialize( mTextureGpuManager, miscParams );

        return win;
    }
    //-------------------------------------------------------------------------
    const FastArray<VulkanPhysicalDevice> &VulkanRenderSystem::getVulkanPhysicalDevices() const
    {
        return mInstance->mVulkanPhysicalDevices;
    }
    //---------------------------------------------------------------------
    bool VulkanRenderSystem::isDeviceLost() { return mDevice && mDevice->isDeviceLost(); }
    //-------------------------------------------------------------------------
    bool VulkanRenderSystem::validateDevice( bool forceDeviceElection )
    {
        if( mDevice == nullptr )
            return false;

        // Jahshaka (fork d014b064f+1bccc3f93 (was 0068)): an EXTERNAL device or instance used to return
        // false here UNCONDITIONALLY - and Root::_fireFrameStarted treats a false from
        // validateDevice as a VETO on the frame (OgreRoot.cpp), so an engine booted on
        // somebody else's VkDevice (the OpenXR route: the runtime creates the device via
        // xrCreateVulkanDeviceKHR) rendered NOTHING, every frame, silently.
        //
        // What is still true is the SECOND half of this function: device election and
        // handleDeviceLost() recreate the instance, the device and every resource, which
        // is meaningless for a device we do not own - the runtime created it, the runtime
        // holds swapchain images on it, and it would have to be told. So the external
        // route keeps NO recovery (a lost external device ends the session; the owner
        // restarts) and this function answers the only question it can honestly answer:
        // is the device still alive?
        if( mDevice->mIsExternal || mInstance->mVkInstanceIsExternal )
            return !mDevice->isDeviceLost();

        bool anotherIsElected = false;
        if( forceDeviceElection )
        {
            // elect new physical device
            LogManager::getSingleton().logMessage( "Vulkan: Create new instance for device detection" );
            std::shared_ptr<VulkanInstance> freshInstance = std::make_shared<VulkanInstance>(
                Root::getSingleton().getAppName(), nullptr, dbgFunc, this );
            auto device = freshInstance->findByName( mVulkanSupport->getSelectedDeviceName() );
            if( device == nullptr )
                return false;

            anotherIsElected = device->physicalDeviceID[0] != mActiveDevice.physicalDeviceID[0] ||
                               device->physicalDeviceID[1] != mActiveDevice.physicalDeviceID[1];
#if OGRE_DEBUG_MODE >= OGRE_DEBUG_HIGH
            anotherIsElected = true;  // simulate switching instance and physical device
#endif
            if( anotherIsElected )
            {
                LogManager::getSingleton().logMessage(
                    "Vulkan: Another device was elected, switching VkInstance and active device" );
                mInstance = freshInstance;
                mActiveDevice = *device;
            }
        }

        // A LOST DEVICE IS NOT RECREATED (Jahshaka fork d014b064f+1bccc3f93 (was 0072)). handleDeviceLost()
        // ends in VulkanDevice::setPhysicalDevice -> destroy() -> vkDestroyDevice,
        // and on NVIDIA 595.84 after an Xid 109 CTX SWITCH TIMEOUT that call does
        // not return: it spins at 100 % of a core inside libnvidia-glcore for
        // ever (lane XID-2 caught it with gdb on the owner's own reproduction --
        // the frame below is Root::_fireFrameStarted, so the UI thread never comes
        // back and the application is frozen, not crashed). A hang is worse than
        // an end for a user.
        //
        // It would not be a recovery either: the host keeps Vulkan objects of its
        // own on this VkDevice (Jahshaka's ray-query tier is one), and nothing
        // tells them a new device exists. So this render system answers the only
        // question it can answer honestly -- the device is gone -- and leaves the
        // ending to the host, which is expected to say so and quit.
        if( mDevice->isDeviceLost() )
        {
            if( !mReportedDeviceLost )
            {
                mReportedDeviceLost = true;
                LogManager::getSingleton().logMessage(
                    "Vulkan: THE DEVICE WAS LOST AND IS NOT RECREATED. Check the system log for "
                    "an NVRM Xid / GPU reset around this time. The application must end.",
                    LML_CRITICAL );
            }
            return false;
        }

        // recreate logical device with all resources (a device ELECTION on a live
        // device, not a loss)
        if( anotherIsElected )
        {
            handleDeviceLost();

            return !mDevice->isDeviceLost();
        }

        return true;
    }
    //-------------------------------------------------------------------------
    void VulkanRenderSystem::handleDeviceLost()
    {
        // recreate logical device with all resources
        LogManager::getSingleton().logMessage( "Vulkan: Device was lost, recreating." );

        Timer timer;
        uint64 startTime = timer.getMicroseconds();

        destroyVkResources0();

        // release device depended resources
        fireEvent( "DeviceLost" );

        Root::getSingleton().getCompositorManager2()->_releaseManualHardwareResources();
        SceneManagerEnumerator::SceneManagerIterator scnIt =
            SceneManagerEnumerator::getSingleton().getSceneManagerIterator();
        while( scnIt.hasMoreElements() )
            scnIt.getNext()->_releaseManualHardwareResources();

        Root::getSingleton().getHlmsManager()->_changeRenderSystem( (RenderSystem *)0 );

        MeshManager::getSingleton().unloadAll( Resource::LF_MARKED_FOR_RELOAD );

        notifyDeviceLost();

        destroyVkResources1();
        static_cast<VulkanTextureGpuManager *>( mTextureGpuManager )->destroyVkResources();
        static_cast<VulkanVaoManager *>( mVaoManager )->destroyVkResources();

        // Release all automatic temporary buffers and free unused
        // temporary buffers, so we doesn't need to recreate them,
        // and they will reallocate on demand.
        v1::HardwareBufferManager::getSingleton()._releaseBufferCopies( true );

        // recreate device
        mDevice->setPhysicalDevice( mInstance, mActiveDevice, nullptr );

        static_cast<VulkanVaoManager *>( mVaoManager )->createVkResources();
        static_cast<VulkanTextureGpuManager *>( mTextureGpuManager )->createVkResources();
        createVkResources();

        // recreate device depended resources
        notifyDeviceRestored();

        Root::getSingleton().getHlmsManager()->_changeRenderSystem( this );

        v1::MeshManager::getSingleton().reloadAll( Resource::LF_PRESERVE_STATE );
        MeshManager::getSingleton().reloadAll( Resource::LF_MARKED_FOR_RELOAD );

        Root::getSingleton().getCompositorManager2()->_restoreManualHardwareResources();
        scnIt = SceneManagerEnumerator::getSingleton().getSceneManagerIterator();
        while( scnIt.hasMoreElements() )
            scnIt.getNext()->_restoreManualHardwareResources();

        fireEvent( "DeviceRestored" );

        uint64 passedTime = ( timer.getMicroseconds() - startTime ) / 1000;
        LogManager::getSingleton().logMessage( "Vulkan: Device was restored in " +
                                               StringConverter::toString( passedTime ) + "ms" );
    }
    //-------------------------------------------------------------------------
    void VulkanRenderSystem::_notifyDeviceStalled()
    {
        v1::VulkanHardwareBufferManager *hwBufferMgr =
            static_cast<v1::VulkanHardwareBufferManager *>( mHardwareBufferManager );
        VulkanVaoManager *vaoManager = static_cast<VulkanVaoManager *>( mVaoManager );

        hwBufferMgr->_notifyDeviceStalled();
        vaoManager->_notifyDeviceStalled();
    }
    //-------------------------------------------------------------------------
    String VulkanRenderSystem::getErrorDescription( long errorNumber ) const { return BLANKSTRING; }
    //-------------------------------------------------------------------------
    void VulkanRenderSystem::_useLights( const LightList &lights, unsigned short limit ) {}
    //-------------------------------------------------------------------------
    void VulkanRenderSystem::_setWorldMatrix( const Matrix4 &m ) {}
    //-------------------------------------------------------------------------
    void VulkanRenderSystem::_setViewMatrix( const Matrix4 &m ) {}
    //-------------------------------------------------------------------------
    void VulkanRenderSystem::_setProjectionMatrix( const Matrix4 &m ) {}
    //-------------------------------------------------------------------------
    void VulkanRenderSystem::_setSurfaceParams( const ColourValue &ambient, const ColourValue &diffuse,
                                                const ColourValue &specular, const ColourValue &emissive,
                                                Real shininess, TrackVertexColourType tracking )
    {
    }
    //-------------------------------------------------------------------------
    void VulkanRenderSystem::_setPointSpritesEnabled( bool enabled ) {}
    //-------------------------------------------------------------------------
    void VulkanRenderSystem::_setPointParameters( Real size, bool attenuationEnabled, Real constant,
                                                  Real linear, Real quadratic, Real minSize,
                                                  Real maxSize )
    {
    }
    //-------------------------------------------------------------------------
    void VulkanRenderSystem::flushUAVs()
    {
        if( mUavRenderingDirty )
        {
            if( !mUavRenderingDescSet )
            {
                if( mGlobalTable.bakedDescriptorSets[BakedDescriptorSets::UavBuffers] )
                {
                    mGlobalTable.bakedDescriptorSets[BakedDescriptorSets::UavBuffers] = 0;
                    mGlobalTable.bakedDescriptorSets[BakedDescriptorSets::UavTextures] = 0;
                    mGlobalTable.dirtyBakedUavs = true;
                    mTableDirty = true;
                }
            }
            else
            {
                VulkanDescriptorSetUav *vulkanSet =
                    reinterpret_cast<VulkanDescriptorSetUav *>( mUavRenderingDescSet->mRsData );
                if( mGlobalTable.bakedDescriptorSets[BakedDescriptorSets::UavBuffers] !=
                    &vulkanSet->mWriteDescSets[0] )
                {
                    mGlobalTable.bakedDescriptorSets[BakedDescriptorSets::UavBuffers] =
                        &vulkanSet->mWriteDescSets[0];
                    mGlobalTable.bakedDescriptorSets[BakedDescriptorSets::UavTextures] =
                        &vulkanSet->mWriteDescSets[1];
                    mGlobalTable.dirtyBakedUavs = true;
                    mTableDirty = true;
                }
            }

            mUavRenderingDirty = false;
        }
    }
    //-------------------------------------------------------------------------
    void VulkanRenderSystem::_setParamBuffer( GpuProgramType shaderStage,
                                              const VkDescriptorBufferInfo &bufferInfo )
    {
        if( shaderStage != GPT_COMPUTE_PROGRAM )
        {
            if( mGlobalTable.paramsBuffer[shaderStage].buffer != bufferInfo.buffer ||
                mGlobalTable.paramsBuffer[shaderStage].offset != bufferInfo.offset ||
                mGlobalTable.paramsBuffer[shaderStage].range != bufferInfo.range )
            {
                mGlobalTable.paramsBuffer[shaderStage] = bufferInfo;
                mGlobalTable.dirtyParamsBuffer = true;
                mTableDirty = true;
            }
        }
        else
        {
            if( mComputeTable.paramsBuffer[shaderStage].buffer != bufferInfo.buffer ||
                mComputeTable.paramsBuffer[shaderStage].offset != bufferInfo.offset ||
                mComputeTable.paramsBuffer[shaderStage].range != bufferInfo.range )
            {
                mComputeTable.paramsBuffer[shaderStage] = bufferInfo;
                mComputeTable.dirtyParamsBuffer = true;
                mComputeTableDirty = true;
            }
        }
    }
    //-------------------------------------------------------------------------
    void VulkanRenderSystem::_setConstBuffer( size_t slot, const VkDescriptorBufferInfo &bufferInfo )
    {
        OGRE_ASSERT_MEDIUM( slot < NUM_BIND_CONST_BUFFERS );
        if( mGlobalTable.constBuffers[slot].buffer != bufferInfo.buffer ||
            mGlobalTable.constBuffers[slot].offset != bufferInfo.offset ||
            mGlobalTable.constBuffers[slot].range != bufferInfo.range )
        {
            mGlobalTable.constBuffers[slot] = bufferInfo;
            mGlobalTable.minDirtySlotConst = std::min( mGlobalTable.minDirtySlotConst, (uint8)slot );
            mTableDirty = true;
        }
    }
    //-------------------------------------------------------------------------
    void VulkanRenderSystem::_setConstBufferCS( size_t slot, const VkDescriptorBufferInfo &bufferInfo )
    {
        OGRE_ASSERT_MEDIUM( slot < NUM_BIND_CONST_BUFFERS );
        if( mComputeTable.constBuffers[slot].buffer != bufferInfo.buffer ||
            mComputeTable.constBuffers[slot].offset != bufferInfo.offset ||
            mComputeTable.constBuffers[slot].range != bufferInfo.range )
        {
            mComputeTable.constBuffers[slot] = bufferInfo;
            mComputeTable.minDirtySlotConst = std::min( mComputeTable.minDirtySlotConst, (uint8)slot );
            mComputeTableDirty = true;
        }
    }
    //-------------------------------------------------------------------------
    void VulkanRenderSystem::_setTexBuffer( size_t slot, VkBufferView bufferView )
    {
        OGRE_ASSERT_MEDIUM( slot < NUM_BIND_TEX_BUFFERS );
        if( mGlobalTable.texBuffers[slot] != bufferView )
        {
            mGlobalTable.texBuffers[slot] = bufferView;
            mGlobalTable.minDirtySlotTexBuffer =
                std::min( mGlobalTable.minDirtySlotTexBuffer, (uint8)slot );
            mTableDirty = true;
        }
    }
    //-------------------------------------------------------------------------
    void VulkanRenderSystem::_setTexBufferCS( size_t slot, VkBufferView bufferView )
    {
        OGRE_ASSERT_MEDIUM( slot < NUM_BIND_TEX_BUFFERS );
        if( mComputeTable.texBuffers[slot] != bufferView )
        {
            mComputeTable.texBuffers[slot] = bufferView;
            mComputeTable.minDirtySlotTexBuffer =
                std::min( mComputeTable.minDirtySlotTexBuffer, (uint8)slot );
            mComputeTableDirty = true;
        }
    }
    //-------------------------------------------------------------------------
    void VulkanRenderSystem::_setReadOnlyBuffer( size_t slot, const VkDescriptorBufferInfo &bufferInfo )
    {
        OGRE_ASSERT_MEDIUM( slot < NUM_BIND_READONLY_BUFFERS );
        if( mGlobalTable.readOnlyBuffers[slot].buffer != bufferInfo.buffer ||
            mGlobalTable.readOnlyBuffers[slot].offset != bufferInfo.offset ||
            mGlobalTable.readOnlyBuffers[slot].range != bufferInfo.range )
        {
            mGlobalTable.readOnlyBuffers[slot] = bufferInfo;
            mGlobalTable.minDirtySlotReadOnlyBuffer =
                std::min( mGlobalTable.minDirtySlotReadOnlyBuffer, (uint8)slot );
            mTableDirty = true;
        }
    }
#ifdef OGRE_VK_WORKAROUND_ADRENO_6xx_READONLY_IS_TBUFFER
    //-------------------------------------------------------------------------
    void VulkanRenderSystem::_setReadOnlyBuffer( size_t slot, VkBufferView bufferView )
    {
        OGRE_ASSERT_MEDIUM( slot < NUM_BIND_READONLY_BUFFERS );
        if( mGlobalTable.readOnlyBuffers2[slot] != bufferView )
        {
            mGlobalTable.readOnlyBuffers2[slot] = bufferView;
            mGlobalTable.minDirtySlotReadOnlyBuffer =
                std::min( mGlobalTable.minDirtySlotReadOnlyBuffer, (uint8)slot );
            mTableDirty = true;
        }
    }
#endif
    //-------------------------------------------------------------------------
    void VulkanRenderSystem::_setCurrentDeviceFromTexture( TextureGpu *texture ) {}
    //-------------------------------------------------------------------------
#if OGRE_DEBUG_MODE >= OGRE_DEBUG_HIGH
    static void checkTextureLayout( const TextureGpu *texture,
                                    RenderPassDescriptor *currentRenderPassDescriptor )
    {
        OGRE_ASSERT_HIGH( dynamic_cast<const VulkanTextureGpu *>( texture ) );
        const VulkanTextureGpu *tex = static_cast<const VulkanTextureGpu *>( texture );

        if( tex->isDataReady() && tex->mCurrLayout != VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL &&
            tex->mCurrLayout != VK_IMAGE_LAYOUT_DEPTH_STENCIL_READ_ONLY_OPTIMAL )
        {
            TextureGpu *targetTex;
            uint8 targetMip;
            currentRenderPassDescriptor->findAnyTexture( &targetTex, targetMip );
            String texName = targetTex ? targetTex->getNameStr() : "";
            OGRE_EXCEPT( Exception::ERR_INVALID_STATE,
                         "Texture " + tex->getNameStr() +
                             " is not in ResourceLayout::Texture nor RenderTargetReadOnly."
                             " Did you forget to expose it to  compositor? "
                             "Currently rendering to target: " +
                             texName,
                         "VulkanRenderSystem::checkTextureLayout" );
        }
    }
#endif
    //-------------------------------------------------------------------------
    void VulkanRenderSystem::_setTexture( size_t unit, TextureGpu *texPtr, bool bDepthReadOnly )
    {
        OGRE_ASSERT_MEDIUM( unit < NUM_BIND_TEXTURES );
        if( texPtr )
        {
            VulkanTextureGpu *tex = static_cast<VulkanTextureGpu *>( texPtr );

#if OGRE_DEBUG_MODE >= OGRE_DEBUG_HIGH
            checkTextureLayout( tex, mCurrentRenderPassDescriptor );
#endif
            const VkImageLayout targetLayout = bDepthReadOnly
                                                   ? VK_IMAGE_LAYOUT_DEPTH_STENCIL_READ_ONLY_OPTIMAL
                                                   : VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;

            if( mGlobalTable.textures[unit].imageView != tex->getDefaultDisplaySrv() ||
                mGlobalTable.textures[unit].imageLayout != targetLayout )
            {
                mGlobalTable.textures[unit].imageView = tex->getDefaultDisplaySrv();
                mGlobalTable.textures[unit].imageLayout = targetLayout;

                mGlobalTable.minDirtySlotTextures =
                    std::min( mGlobalTable.minDirtySlotTextures, (uint8)unit );
                mTableDirty = true;
            }
        }
        else
        {
            if( mGlobalTable.textures[unit].imageView != mDummyTextureView )
            {
                mGlobalTable.textures[unit].imageView = mDummyTextureView;
                mGlobalTable.textures[unit].imageLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
                mGlobalTable.minDirtySlotTextures =
                    std::min( mGlobalTable.minDirtySlotTextures, (uint8)unit );
                mTableDirty = true;
            }
        }
    }
    //-------------------------------------------------------------------------
    void VulkanRenderSystem::_setTextures( uint32 slotStart, const DescriptorSetTexture *set,
                                           uint32 hazardousTexIdx )
    {
#if OGRE_DEBUG_MODE >= OGRE_DEBUG_HIGH
        {
            FastArray<const TextureGpu *>::const_iterator itor = set->mTextures.begin();
            FastArray<const TextureGpu *>::const_iterator endt = set->mTextures.end();

            while( itor != endt )
            {
                checkTextureLayout( *itor, mCurrentRenderPassDescriptor );
                ++itor;
            }
        }
#endif
        VulkanDescriptorSetTexture *vulkanSet =
            reinterpret_cast<VulkanDescriptorSetTexture *>( set->mRsData );

        VkWriteDescriptorSet *writeDescSet = &vulkanSet->mWriteDescSet;
        if( hazardousTexIdx < set->mTextures.size() &&
            mCurrentRenderPassDescriptor->hasAttachment( set->mTextures[hazardousTexIdx] ) )
        {
            vulkanSet->setHazardousTex( *set, hazardousTexIdx,
                                        static_cast<VulkanTextureGpuManager *>( mTextureGpuManager ) );
            writeDescSet = &vulkanSet->mWriteDescSetHazardous;
        }

        if( mGlobalTable.bakedDescriptorSets[BakedDescriptorSets::Textures] != writeDescSet )
        {
            mGlobalTable.bakedDescriptorSets[BakedDescriptorSets::ReadOnlyBuffers] = 0;
            mGlobalTable.bakedDescriptorSets[BakedDescriptorSets::TexBuffers] = 0;
            mGlobalTable.bakedDescriptorSets[BakedDescriptorSets::Textures] = writeDescSet;
            mGlobalTable.dirtyBakedTextures = true;
            mTableDirty = true;
        }
    }
    //-------------------------------------------------------------------------
    void VulkanRenderSystem::_setTextures( uint32 slotStart, const DescriptorSetTexture2 *set )
    {
#if OGRE_DEBUG_MODE >= OGRE_DEBUG_HIGH
        {
            FastArray<DescriptorSetTexture2::Slot>::const_iterator itor = set->mTextures.begin();
            FastArray<DescriptorSetTexture2::Slot>::const_iterator endt = set->mTextures.end();

            while( itor != endt )
            {
                if( itor->isTexture() )
                    checkTextureLayout( itor->getTexture().texture, mCurrentRenderPassDescriptor );
                ++itor;
            }
        }
#endif
        VulkanDescriptorSetTexture2 *vulkanSet =
            reinterpret_cast<VulkanDescriptorSetTexture2 *>( set->mRsData );

        if( mGlobalTable.bakedDescriptorSets[BakedDescriptorSets::ReadOnlyBuffers] !=
            &vulkanSet->mWriteDescSets[0] )
        {
            mGlobalTable.bakedDescriptorSets[BakedDescriptorSets::ReadOnlyBuffers] =
                &vulkanSet->mWriteDescSets[0];
            mGlobalTable.bakedDescriptorSets[BakedDescriptorSets::TexBuffers] =
                &vulkanSet->mWriteDescSets[1];
            mGlobalTable.bakedDescriptorSets[BakedDescriptorSets::Textures] =
                &vulkanSet->mWriteDescSets[2];
            mGlobalTable.dirtyBakedTextures = true;
            mTableDirty = true;
        }
    }
    //-------------------------------------------------------------------------
    void VulkanRenderSystem::_setSamplers( uint32 slotStart, const DescriptorSetSampler *set )
    {
        VulkanDescriptorSetSampler *vulkanSet =
            reinterpret_cast<VulkanDescriptorSetSampler *>( set->mRsData );

        if( mGlobalTable.bakedDescriptorSets[BakedDescriptorSets::Samplers] !=
            &vulkanSet->mWriteDescSet )
        {
            mGlobalTable.bakedDescriptorSets[BakedDescriptorSets::Samplers] = &vulkanSet->mWriteDescSet;
            mGlobalTable.dirtyBakedSamplers = true;
            mTableDirty = true;
        }
    }
    //-------------------------------------------------------------------------
    void VulkanRenderSystem::_setTexturesCS( uint32 slotStart, const DescriptorSetTexture *set )
    {
        VulkanDescriptorSetTexture *vulkanSet =
            reinterpret_cast<VulkanDescriptorSetTexture *>( set->mRsData );

        if( mComputeTable.bakedDescriptorSets[BakedDescriptorSets::Textures] !=
            &vulkanSet->mWriteDescSet )
        {
            mComputeTable.bakedDescriptorSets[BakedDescriptorSets::ReadOnlyBuffers] = 0;
            mComputeTable.bakedDescriptorSets[BakedDescriptorSets::TexBuffers] = 0;
            mComputeTable.bakedDescriptorSets[BakedDescriptorSets::Textures] = &vulkanSet->mWriteDescSet;
            mComputeTable.dirtyBakedTextures = true;
            mComputeTableDirty = true;
        }
    }
    //-------------------------------------------------------------------------
    void VulkanRenderSystem::_setTexturesCS( uint32 slotStart, const DescriptorSetTexture2 *set )
    {
        VulkanDescriptorSetTexture2 *vulkanSet =
            reinterpret_cast<VulkanDescriptorSetTexture2 *>( set->mRsData );

        if( mComputeTable.bakedDescriptorSets[BakedDescriptorSets::ReadOnlyBuffers] !=
            &vulkanSet->mWriteDescSets[0] )
        {
            mComputeTable.bakedDescriptorSets[BakedDescriptorSets::ReadOnlyBuffers] =
                &vulkanSet->mWriteDescSets[0];
            mComputeTable.bakedDescriptorSets[BakedDescriptorSets::TexBuffers] =
                &vulkanSet->mWriteDescSets[1];
            mComputeTable.bakedDescriptorSets[BakedDescriptorSets::Textures] =
                &vulkanSet->mWriteDescSets[2];
            mComputeTable.dirtyBakedTextures = true;
            mComputeTableDirty = true;
        }
    }
    //-------------------------------------------------------------------------
    void VulkanRenderSystem::_setSamplersCS( uint32 slotStart, const DescriptorSetSampler *set )
    {
        VulkanDescriptorSetSampler *vulkanSet =
            reinterpret_cast<VulkanDescriptorSetSampler *>( set->mRsData );

        if( mComputeTable.bakedDescriptorSets[BakedDescriptorSets::Samplers] !=
            &vulkanSet->mWriteDescSet )
        {
            mComputeTable.bakedDescriptorSets[BakedDescriptorSets::Samplers] = &vulkanSet->mWriteDescSet;
            mComputeTable.dirtyBakedSamplers = true;
            mComputeTableDirty = true;
        }
    }
    //-------------------------------------------------------------------------
    void VulkanRenderSystem::_setUavCS( uint32 slotStart, const DescriptorSetUav *set )
    {
        VulkanDescriptorSetUav *vulkanSet = reinterpret_cast<VulkanDescriptorSetUav *>( set->mRsData );

        if( mComputeTable.bakedDescriptorSets[BakedDescriptorSets::UavBuffers] !=
            &vulkanSet->mWriteDescSets[0] )
        {
            mComputeTable.bakedDescriptorSets[BakedDescriptorSets::UavBuffers] =
                &vulkanSet->mWriteDescSets[0];
            mComputeTable.bakedDescriptorSets[BakedDescriptorSets::UavTextures] =
                &vulkanSet->mWriteDescSets[1];
            mComputeTable.dirtyBakedUavs = true;
            mComputeTableDirty = true;
        }
    }
    //-------------------------------------------------------------------------
    void VulkanRenderSystem::_setTextureCoordCalculation( size_t unit, TexCoordCalcMethod m,
                                                          const Frustum *frustum )
    {
    }
    //-------------------------------------------------------------------------
    void VulkanRenderSystem::_setTextureBlendMode( size_t unit, const LayerBlendModeEx &bm ) {}
    //-------------------------------------------------------------------------
    void VulkanRenderSystem::_setTextureMatrix( size_t unit, const Matrix4 &xform ) {}
    //-------------------------------------------------------------------------
    void VulkanRenderSystem::_setIndirectBuffer( IndirectBufferPacked *indirectBuffer )
    {
        if( mVaoManager->supportsIndirectBuffers() )
        {
            if( indirectBuffer )
            {
                VulkanBufferInterface *bufferInterface =
                    static_cast<VulkanBufferInterface *>( indirectBuffer->getBufferInterface() );
                mIndirectBuffer = bufferInterface->getVboName();
            }
            else
            {
                mIndirectBuffer = 0;
            }
        }
        else
        {
            if( indirectBuffer )
                mSwIndirectBufferPtr = indirectBuffer->getSwBufferPtr();
            else
                mSwIndirectBufferPtr = 0;
        }
    }
    //-------------------------------------------------------------------------
    RenderPassDescriptor *VulkanRenderSystem::createRenderPassDescriptor()
    {
        VulkanRenderPassDescriptor *retVal =
            OGRE_NEW VulkanRenderPassDescriptor( &mDevice->mGraphicsQueue, this );
        mRenderPassDescs.insert( retVal );
        return retVal;
    }
    //-------------------------------------------------------------------------
    bool VulkanRenderSystem::_jahComputeParamsFit( const HlmsComputePso &pso ) const
    {
        if( !pso.computeShader || !pso.computeParams )
            return true;
        const VulkanProgram *shader =
            static_cast<const VulkanProgram *>( pso.computeShader->_getBindingDelegate() );
        return !shader || shader->jahParamsFit( *pso.computeParams );
    }
    //-------------------------------------------------------------------------
    void VulkanRenderSystem::_hlmsComputePipelineStateObjectCreated( HlmsComputePso *newPso )
    {
#if OGRE_DEBUG_MODE >= OGRE_DEBUG_MEDIUM
        debugLogPso( newPso );
#endif

        VkComputePipelineCreateInfo computeInfo;
        makeVkStruct( computeInfo, VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO );

        VulkanProgram *computeShader =
            static_cast<VulkanProgram *>( newPso->computeShader->_getBindingDelegate() );
        computeShader->fillPipelineShaderStageCi( computeInfo.stage );

        VulkanRootLayout *rootLayout = computeShader->getRootLayout();

        // (Jahshaka, SHADER-SYSTEM-1 7.7) THE SHARE: the content's pipeline - the module the driver is given and the
        // layout it is built against - made already or being made, serves.
        // (Jahshaka, SHADER-SYSTEM-1 stage 8) the compile report's entry, its bracket from here: a share's is its wait
        VulkanDevice::JahFeedback jahFb;
        mDevice->jahFeedbackBegin( jahFb, computeInfo.pNext );
        JahComputeShareKey key;
        const std::vector<uint32> &spirv = computeShader->getSpirv();
        MurmurHash3_x64_128( spirv.data(), static_cast<int>( spirv.size() * sizeof( uint32 ) ), IdString::Seed,
                             key.source );
        key.rootLayout = rootLayout;
        JahComputeShare *share;
        {
            std::unique_lock<std::mutex> lock( mJahComputeShareMutex );
            share = &mJahComputeShares[key];  // a map's node: stable while building or held
            mJahComputeShareBuilt.wait( lock, [share] { return !share->building; } );
            if( share->pipeline )
            {
                if( share->refs++ == 0u )
                    --mJahComputePooled;  // back out of the pool
                share->lastUse = ++mJahComputeShareClock;
                newPso->rsData = new VulkanHlmsPso( share->pipeline, rootLayout );
                lock.unlock();
                VulkanDevice::jahFeedbackNote( jahFb, JahKindCompute, computeShader->getName().c_str(), JahShared );
                return;
            }
            share->building = true;
        }
        // (Jahshaka, SHADER-SYSTEM-1 batch 2's final read R3) THE CLAIM's EXIT GUARD: a throw between the claim above
        // and the create's end (createVulkanHandles refuses a root layout the global binding table cannot hold) gives
        // the claim back, so the next create of the same content builds - and meets the same refusal - instead of
        // waiting at the wait above for a build nobody runs. The entry stays (a waiter holds its node).
        struct ShareClaim
        {
            VulkanRenderSystem *rs;
            JahComputeShare *share;
            ~ShareClaim()
            {
                if( !share )
                    return;
                std::lock_guard<std::mutex> lock( rs->mJahComputeShareMutex );
                share->building = false;
                rs->mJahComputeShareBuilt.notify_all();
            }
        } claim = { this, share };

        computeInfo.layout = rootLayout->createVulkanHandles();

#if OGRE_DEBUG_MODE >= OGRE_DEBUG_HIGH
        mValidationError = false;
#endif

        VkPipeline vulkanPso = 0u;
        const std::chrono::steady_clock::time_point jahT0 = std::chrono::steady_clock::now();
        VkResult result = vkCreateComputePipelines( mDevice->mDevice, mDevice->mPipelineCache, 1u,
                                                    &computeInfo, 0, &vulkanPso );
        // (Jahshaka) the driver's time (RenderSystem::getJahCompileCosts)
        _jahNoteComputePso( static_cast<uint64>( std::chrono::duration_cast<std::chrono::microseconds>(
                                                     std::chrono::steady_clock::now() - jahT0 )
                                                     .count() ) );
        VulkanDevice::jahFeedbackNote( jahFb, JahKindCompute, computeShader->getName().c_str(),
                                       VulkanDevice::jahResultOf( result ) );
        {
            // The create is over, made or failed: a waiter takes the pipeline, or makes it itself.
            std::lock_guard<std::mutex> lock( mJahComputeShareMutex );
            share->building = false;
            claim.share = 0;  // given back here, under the lock
            if( result == VK_SUCCESS )
            {
                share->pipeline = vulkanPso;
                share->refs = 1u;
                share->lastUse = ++mJahComputeShareClock;
                mJahComputeShareOf[vulkanPso] = key;
            }
            mJahComputeShareBuilt.notify_all();
        }
        checkVkResult( mDevice, result, "vkCreateComputePipelines" );

#if OGRE_DEBUG_MODE >= OGRE_DEBUG_MEDIUM
        if( mValidationError )
        {
            LogManager::getSingleton().logMessage( "Validation error:" );

            if( newPso->computeShader )
            {
                VulkanProgram *shader =
                    static_cast<VulkanProgram *>( newPso->computeShader->_getBindingDelegate() );

                String debugDump;
                shader->debugDump( debugDump );
                LogManager::getSingleton().logMessage( debugDump );
            }
        }
#endif

        VulkanHlmsPso *pso = new VulkanHlmsPso( vulkanPso, rootLayout );
        newPso->rsData = pso;
    }
    //-------------------------------------------------------------------------
    void VulkanRenderSystem::_hlmsComputePipelineStateObjectDestroyed( HlmsComputePso *pso )
    {
        if( pso == mComputePso )
        {
            mComputePso = 0;
            mComputeTable.setAllDirty();
            mComputeTableDirty = true;
        }

        // NOTE: right now we never skip compute pipeline creation, but better be safe than sorry
        OGRE_ASSERT_LOW( pso->rsData );
        if( VulkanHlmsPso *vulkanPso = static_cast<VulkanHlmsPso *>( pso->rsData ) )
        {
            pso->rsData = 0;
            jahReleaseComputePipeline( vulkanPso->pso );
            delete vulkanPso;
        }
    }
    //-------------------------------------------------------------------------
    void VulkanRenderSystem::jahReleaseComputePipeline( VkPipeline pipeline )
    {
        std::lock_guard<std::mutex> lock( mJahComputeShareMutex );
        std::map<VkPipeline, JahComputeShareKey>::iterator of = mJahComputeShareOf.find( pipeline );
        OGRE_ASSERT_LOW( of != mJahComputeShareOf.end() );
        JahComputeShareMap::iterator it = mJahComputeShares.find( of->second );
        if( --it->second.refs > 0u )
            return;
        // A pipeline in use by a frame in flight is destroyed by Ogre's delayed destroy, never at once.
        const auto destroy = [this]( JahComputeShareMap::iterator e )
        {
            delayed_vkDestroyPipeline( mVaoManager, mDevice->mDevice, e->second.pipeline, 0 );
            mJahComputeShareOf.erase( e->second.pipeline );
            mJahComputeShares.erase( e );
        };
        if( !mJahComputePoolOpen )
        {
            destroy( it );
            return;
        }
        it->second.lastUse = ++mJahComputeShareClock;
        if( ++mJahComputePooled <= kComputePipelinePool )
            return;
        // THE BOUND: the least recently used pooled pipeline goes.
        JahComputeShareMap::iterator lru = mJahComputeShares.end();
        for( JahComputeShareMap::iterator e = mJahComputeShares.begin(); e != mJahComputeShares.end(); ++e )
        {
            if( e->second.refs == 0u && e->second.pipeline && !e->second.building &&
                ( lru == mJahComputeShares.end() || e->second.lastUse < lru->second.lastUse ) )
            {
                lru = e;
            }
        }
        destroy( lru );
        --mJahComputePooled;
    }
    //-------------------------------------------------------------------------
    void VulkanRenderSystem::_beginFrame() {}
    //-------------------------------------------------------------------------
    void VulkanRenderSystem::_endFrame() {}
    //-------------------------------------------------------------------------
    void VulkanRenderSystem::_notifyActiveEncoderEnded( bool callEndRenderPassDesc )
    {
        // VulkanQueue::endRenderEncoder gets called either because
        //  * Another encoder was required. Thus we interrupted and callEndRenderPassDesc = true
        //  * endRenderPassDescriptor called us. Thus callEndRenderPassDesc = false
        //  * executeRenderPassDescriptorDelayedActions called us. Thus callEndRenderPassDesc = false
        // In all cases, when callEndRenderPassDesc = true, it also implies rendering was
        // interrupted.
        if( callEndRenderPassDesc )
            endRenderPassDescriptor( true );

        mUavRenderingDirty = true;
        mGlobalTable.setAllDirty();
        mTableDirty = true;
        mPso = 0;
    }
    //-------------------------------------------------------------------------
    void VulkanRenderSystem::_notifyActiveComputeEnded()
    {
        mComputePso = 0;
        mComputeTable.setAllDirty();
        mComputeTableDirty = true;
    }
    //-------------------------------------------------------------------------
    void VulkanRenderSystem::_beginFrameOnce()
    {
        // Jahshaka (ENGINE-UPGRADE-ASYNC, the stage-2 read's W3): a bracket a throw left open
        // would block the graphics queue for this frame and every later one.
        if( mDevice->mAsyncCompute )
            mDevice->mAsyncCompute->_closeLeakedBracket( "the frame's begin" );
        RenderSystem::_beginFrameOnce();
        // Jahshaka (ENGINE-UPGRADE-ASYNC stage 0): THE CAPTURE SPLIT. Under the pass-label
        // switch the frame's head -- everything recorded since the previous frame's swap: the
        // uploads and every job the host runs before the compositor (the GI's pre-frame
        // update) -- is closed and submitted on its own, so a GPU trace shows it as one
        // workload and the compositor's frame as the next. Off: nothing happens here.
        if( mJahHeadLabelOpen )
        {
            endRenderPassDescriptor( false );
            debugAnnotationPop();
            mJahHeadLabelOpen = false;
            mDevice->commitAndNextCommandBuffer( SubmissionType::FlushOnly );
        }
    }
    //-------------------------------------------------------------------------
    void VulkanRenderSystem::_endFrameOnce()
    {
        RenderSystem::_endFrameOnce();
        endRenderPassDescriptor( false );
        mDevice->commitAndNextCommandBuffer( SubmissionType::EndFrameAndSwap );
        if( VulkanInstance::jahPassLabelsRequested() && mInstance->CmdBeginDebugUtilsLabelEXT )
        {
            // The next frame's head opens here, in the command buffer after the swap.
            debugAnnotationPush( "jah.frame.head" );
            mJahHeadLabelOpen = true;
        }
    }
    //-------------------------------------------------------------------------
    void VulkanRenderSystem::_setHlmsSamplerblock( uint8 texUnit, const HlmsSamplerblock *samplerblock )
    {
        OGRE_ASSERT_MEDIUM( texUnit < NUM_BIND_SAMPLERS );
        if( !samplerblock )
        {
            if( mGlobalTable.samplers[texUnit].sampler != mDummySampler )
            {
                mGlobalTable.samplers[texUnit].sampler = mDummySampler;
                mGlobalTable.minDirtySlotSamplers =
                    std::min( mGlobalTable.minDirtySlotSamplers, texUnit );
                mTableDirty = true;
            }
        }
        else
        {
#if OGRE_ARCH_TYPE == OGRE_ARCHITECTURE_64
            VkSampler textureSampler = static_cast<VkSampler>( samplerblock->mRsData );
#else  // VK handles are always 64bit, even on 32bit systems
            VkSampler textureSampler = *static_cast<VkSampler *>( samplerblock->mRsData );
#endif
            if( mGlobalTable.samplers[texUnit].sampler != textureSampler )
            {
                mGlobalTable.samplers[texUnit].sampler = textureSampler;
                mGlobalTable.minDirtySlotSamplers =
                    std::min( mGlobalTable.minDirtySlotSamplers, texUnit );
                mTableDirty = true;
            }
        }
    }
    //-------------------------------------------------------------------------
    void VulkanRenderSystem::_setPipelineStateObject( const HlmsPso *pso )
    {
        mDevice->_jahRequireGraphics( "a graphics pipeline bind (_setPipelineStateObject)" );   // Jahshaka (ENGINE-UPGRADE-ASYNC stage 2)
        if( pso && mDevice->mGraphicsQueue.getEncoderState() != VulkanQueue::EncoderGraphicsOpen )
        {
            OGRE_ASSERT_LOW(
                mInterruptedRenderCommandEncoder &&
                "Encoder can't be in EncoderGraphicsOpen at this stage if rendering was interrupted."
                " Did you call executeRenderPassDescriptorDelayedActions?" );
            executeRenderPassDescriptorDelayedActions( false );
        }

        // check, if we deferred pipeline compilation due to the skipped deadline
        // TODO: set some fallback? Dummy here, or more clever at compilation site?
        // this also ensures, that if mPso is not null then mPso->rsData is valid
        if( pso && !pso->rsData )
            pso = 0;

        if( mPso != pso )
        {
            if( pso )
            {
                VulkanRootLayout *oldRootLayout = 0;
                if( mPso )
                    oldRootLayout = static_cast<VulkanHlmsPso *>( mPso->rsData )->rootLayout;

                OGRE_ASSERT_LOW( pso->rsData );
                VulkanHlmsPso *vulkanPso = static_cast<VulkanHlmsPso *>( pso->rsData );
                VkCommandBuffer cmdBuffer = mDevice->mGraphicsQueue.getCurrentCmdBuffer();
                vkCmdBindPipeline( cmdBuffer, VK_PIPELINE_BIND_POINT_GRAPHICS, vulkanPso->pso );

                if( vulkanPso->rootLayout != oldRootLayout )
                {
                    mGlobalTable.setAllDirty();
                    mTableDirty = true;
                }
            }

            mPso = pso;
        }
    }
    //-------------------------------------------------------------------------
    void VulkanRenderSystem::_setComputePso( const HlmsComputePso *pso )
    {
        mDevice->_jahRecordQueue().getComputeEncoder();

        // check, if we deferred pipeline compilation due to the skipped deadline
        // NOTE: right now we never skip compute pipelines compilations
        // this also ensures, that if mComputePso is not null then mComputePso->rsData is valid
        if( pso && !pso->rsData )
            pso = 0;

        if( mComputePso != pso )
        {
            if( pso )
            {
                VulkanRootLayout *oldRootLayout = 0;
                if( mComputePso )
                    oldRootLayout = static_cast<VulkanHlmsPso *>( mComputePso->rsData )->rootLayout;

                OGRE_ASSERT_LOW( pso->rsData );
                VulkanHlmsPso *vulkanPso = static_cast<VulkanHlmsPso *>( pso->rsData );
                VkCommandBuffer cmdBuffer = mDevice->_jahRecordQueue().getCurrentCmdBuffer();
                vkCmdBindPipeline( cmdBuffer, VK_PIPELINE_BIND_POINT_COMPUTE, vulkanPso->pso );

                if( vulkanPso->rootLayout != oldRootLayout )
                {
                    mComputeTable.setAllDirty();
                    mComputeTableDirty = true;
                }
            }

            mComputePso = pso;
        }
    }
    //-------------------------------------------------------------------------
    VertexElementType VulkanRenderSystem::getColourVertexElementType() const { return VET_COLOUR_ABGR; }
    //-------------------------------------------------------------------------
    uint64 VulkanRenderSystem::_jahGetNumDispatches() const { return mJahDispatches; }
    //-------------------------------------------------------------------------
    void VulkanRenderSystem::jahFillBuffer( BufferPacked *buffer, size_t elemStart, size_t numElems,
                                            uint32 value )
    {
        if( !buffer || buffer->getBufferType() != BT_DEFAULT || buffer->getShadowCopy() )
        {
            OGRE_EXCEPT( Exception::ERR_INVALIDPARAMS,
                         "only a BT_DEFAULT buffer with no shadow copy is filled on the GPU (a dynamic "
                         "one is the host's to write, an immutable one is never written after its "
                         "creation, a shadow copy would go stale)",
                         "VulkanRenderSystem::jahFillBuffer" );
        }
        const size_t numElements = buffer->getNumElements();
        if( elemStart >= numElements )
            return;
        numElems = std::min( numElems, numElements - elemStart );
        const size_t bytesPerElement = buffer->getBytesPerElement();
        const size_t offsetBytes = ( buffer->_getFinalBufferStart() + elemStart ) * bytesPerElement;
        const size_t sizeBytes = numElems * bytesPerElement;
        if( ( offsetBytes % 4u ) != 0u || ( sizeBytes % 4u ) != 0u )
        {
            OGRE_EXCEPT( Exception::ERR_INVALIDPARAMS,
                         "vkCmdFillBuffer fills whole 32-bit words: the byte offset and size must be "
                         "multiples of 4",
                         "VulkanRenderSystem::jahFillBuffer" );
        }
        if( !sizeBytes )
            return;
        buffer->getBufferInterface()->_ensureDelayedImmutableBuffersAreReady();
        OGRE_ASSERT_HIGH( dynamic_cast<VulkanBufferInterface *>( buffer->getBufferInterface() ) );
        VulkanBufferInterface *bufferVk =
            static_cast<VulkanBufferInterface *>( buffer->getBufferInterface() );
        // The record queue, as a GPU copy into the buffer goes (VulkanBufferInterface::copyTo):
        // a routed copy is legal on a compute family.
        VulkanDevice::JahRoutedCopy routed( mDevice );
        VulkanQueue &queue = mDevice->_jahRecordQueue();
        queue.getCopyEncoder( buffer, 0, false, CopyEncTransitionMode::Auto );
        vkCmdFillBuffer( queue.getCurrentCmdBuffer(), bufferVk->getVboName(), offsetBytes, sizeBytes,
                         value );
    }
    //-------------------------------------------------------------------------
    void VulkanRenderSystem::_dispatch( const HlmsComputePso &pso )
    {
        ++mJahDispatches;   // Jahshaka (ENGINE-UPGRADE-ASYNC-3)
        flushRootLayoutCS();

        vkCmdDispatch( mDevice->_jahRecordQueue().getCurrentCmdBuffer(), pso.mNumThreadGroups[0],
                       pso.mNumThreadGroups[1], pso.mNumThreadGroups[2] );
    }
    //-------------------------------------------------------------------------
    void VulkanRenderSystem::_dispatchIndirect( const HlmsComputePso &pso,
                                                BufferPacked *indirectBuffer, size_t offsetBytes,
                                                bool issueBarrier )
    {
        // JAHSHAKA fork 1bccc3f93+a98e2b0af (was 0032) — GPU-driven compute dispatch.
        //
        // The argument buffer has to be a real VkBuffer. Note that Ogre's own
        // IndirectBufferPacked is NOT one on this pin: VulkanVaoManager forces
        // mSupportsIndirectBuffers to false (OgreVulkanVaoManager.cpp:183-184) and emulates
        // indirect DRAW buffers in system memory, so such a buffer carries no
        // BufferInterface at all. UavBufferPacked is the buffer to use — it comes out of the
        // ordinary VBO pools, which are already created with
        // VK_BUFFER_USAGE_INDIRECT_BUFFER_BIT (same file, :1122-1127), and it is the only
        // kind a compute shader can write the counts into anyway.
        VulkanBufferInterface *bufferInterface =
            static_cast<VulkanBufferInterface *>( indirectBuffer->getBufferInterface() );
        if( !bufferInterface )
        {
            OGRE_EXCEPT( Exception::ERR_INVALIDPARAMS,
                         "The indirect dispatch buffer has no GPU representation. "
                         "IndirectBufferPacked is CPU-emulated on Vulkan at this pin; "
                         "use a UavBufferPacked instead.",
                         "VulkanRenderSystem::_dispatchIndirect" );
        }

        const VkDeviceSize bufferOffset =
            indirectBuffer->_getFinalBufferStart() * indirectBuffer->getBytesPerElement() +
            offsetBytes;

        flushRootLayoutCS();

        VkCommandBuffer cmdBuffer = mDevice->_jahRecordQueue().getCurrentCmdBuffer();

        // THE BARRIER THE SOLVER CANNOT EXPRESS.
        //
        // executeResourceTransition's buffer branch only ever sets SHADER_READ/SHADER_WRITE,
        // and ogreToVkStageFlags only knows the six shader stages (:3372-3389, :3510-3520), so
        // VK_ACCESS_INDIRECT_COMMAND_READ_BIT at VK_PIPELINE_STAGE_DRAW_INDIRECT_BIT is
        // unreachable from the BarrierSolver — and BarrierSolver has no assumeTransition()
        // overload for buffers to be told about one after the fact either.
        //
        // So this edge is issued here, by hand, and DELIBERATELY NOT registered with the
        // solver: it is orthogonal to the state the solver tracks. The caller still resolves
        // the buffer's ordinary SSBO transitions (write-by-job-A -> read-by-job-B) the normal
        // way; this adds the second, indirect-read dependency on top and changes no tracked
        // state, so the solver stays coherent by construction rather than by notification.
        // Routing it through executeResourceTransition() would be wrong for a second reason:
        // that function starts with endAllEncoders(), which would close the compute encoder
        // the dispatch about to be recorded is riding in.
        //
        // Scope is the twelve bytes actually read, on the pool buffer's real offset — not a
        // global VkMemoryBarrier — so it cannot accidentally serialise unrelated pool traffic.
        //
        // It covers BOTH producers, because neither path reaches the indirect stage on its
        // own: a compute shader that wrote the counts (the point of the feature) and a
        // TRANSFER that uploaded them (a CPU-seeded argument, and also every buffer's
        // _firstUpload). Ogre's copy encoder does not end with INDIRECT_COMMAND_READ in its
        // destination mask either, so the upload case is the same gap wearing a different
        // hat — measured: with this barrier suppressed, Vulkan synchronization validation
        // reports SYNC-HAZARD-READ-AFTER-WRITE at vkCmdDispatchIndirect naming exactly
        // "must allow VK_ACCESS_2_INDIRECT_COMMAND_READ_BIT at
        // VK_PIPELINE_STAGE_2_DRAW_INDIRECT_BIT", and with it the layer is silent.
        if( issueBarrier )
        {
            VkBufferMemoryBarrier bufferBarrier;
            makeVkStruct( bufferBarrier, VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER );
            bufferBarrier.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_WRITE_BIT;
            bufferBarrier.dstAccessMask = VK_ACCESS_INDIRECT_COMMAND_READ_BIT;
            bufferBarrier.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
            bufferBarrier.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
            bufferBarrier.buffer = bufferInterface->getVboName();
            bufferBarrier.offset = bufferOffset;
            bufferBarrier.size = sizeof( uint32 ) * 3u;

            const VkPipelineStageFlags srcStage =
                VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT;
            const VkPipelineStageFlags queueStages = mDevice->_jahRecordQueue()._jahSupportedStages();
            vkCmdPipelineBarrier( cmdBuffer, srcStage & queueStages,
                                  VK_PIPELINE_STAGE_DRAW_INDIRECT_BIT & queueStages, 0,
                                  0u, 0, 1u, &bufferBarrier, 0u, 0 );
        }

        ++mJahDispatches;   // Jahshaka (ENGINE-UPGRADE-ASYNC-3)
        vkCmdDispatchIndirect( cmdBuffer, bufferInterface->getVboName(), bufferOffset );
    }
    //-------------------------------------------------------------------------
    void VulkanRenderSystem::_setVertexArrayObject( const VertexArrayObject *vao )
    {
        mDevice->_jahRequireGraphics( "a vertex array bind (_setVertexArrayObject)" );   // Jahshaka (ENGINE-UPGRADE-ASYNC stage 2)
        VkBuffer vulkanVertexBuffers[15];
        VkDeviceSize offsets[15];
        memset( offsets, 0, sizeof( offsets ) );

        const VertexBufferPackedVec &vertexBuffers = vao->getVertexBuffers();

        size_t numVertexBuffers = 0;
        VertexBufferPackedVec::const_iterator itor = vertexBuffers.begin();
        VertexBufferPackedVec::const_iterator endt = vertexBuffers.end();

        while( itor != endt )
        {
            VulkanBufferInterface *bufferInterface =
                static_cast<VulkanBufferInterface *>( ( *itor )->getBufferInterface() );
            vulkanVertexBuffers[numVertexBuffers++] = bufferInterface->getVboName();
            ++itor;
        }

        OGRE_ASSERT_LOW( numVertexBuffers < 15u );

        VkCommandBuffer cmdBuffer = mDevice->mGraphicsQueue.getCurrentCmdBuffer();
        if( numVertexBuffers > 0u )
        {
            vkCmdBindVertexBuffers( cmdBuffer, 0, static_cast<uint32>( numVertexBuffers ),
                                    vulkanVertexBuffers, offsets );
        }

        IndexBufferPacked *indexBuffer = vao->getIndexBuffer();
        if( indexBuffer )
        {
            VulkanBufferInterface *bufferInterface =
                static_cast<VulkanBufferInterface *>( indexBuffer->getBufferInterface() );
            vkCmdBindIndexBuffer( cmdBuffer, bufferInterface->getVboName(), 0,
                                  static_cast<VkIndexType>( indexBuffer->getIndexType() ) );
        }
    }
    //-------------------------------------------------------------------------
    void VulkanRenderSystem::flushRootLayout()
    {
        if( !mTableDirty )
            return;

        if( mPso )
        {
            VulkanVaoManager *vaoManager = static_cast<VulkanVaoManager *>( mVaoManager );
            VulkanRootLayout *rootLayout = static_cast<VulkanHlmsPso *>( mPso->rsData )->rootLayout;
            rootLayout->bind( mDevice, vaoManager, mGlobalTable );
        }
        mGlobalTable.reset();
        mTableDirty = false;
    }
    //-------------------------------------------------------------------------
    void VulkanRenderSystem::flushRootLayoutCS()
    {
        if( !mComputeTableDirty )
            return;

        if( mComputePso )
        {
            VulkanVaoManager *vaoManager = static_cast<VulkanVaoManager *>( mVaoManager );
            VulkanRootLayout *rootLayout =
                static_cast<VulkanHlmsPso *>( mComputePso->rsData )->rootLayout;
            rootLayout->bind( mDevice, vaoManager, mComputeTable );
        }
        mComputeTable.reset();
        mComputeTableDirty = false;
    }
    //-------------------------------------------------------------------------
    void VulkanRenderSystem::_render( const CbDrawCallIndexed *cmd )
    {
        mDevice->_jahRequireGraphics( "a draw (vkCmdDraw*)" );   // Jahshaka (ENGINE-UPGRADE-ASYNC stage 2)
        // check, if we deferred pipeline compilation due to the skipped deadline
        if( mPso == nullptr )
            return;

        flushRootLayout();

        VkCommandBuffer cmdBuffer = mDevice->mGraphicsQueue.getCurrentCmdBuffer();
        vkCmdDrawIndexedIndirect( cmdBuffer, mIndirectBuffer,
                                  reinterpret_cast<VkDeviceSize>( cmd->indirectBufferOffset ),
                                  cmd->numDraws, sizeof( CbDrawIndexed ) );
    }
    //-------------------------------------------------------------------------
    void VulkanRenderSystem::_render( const CbDrawCallStrip *cmd )
    {
        mDevice->_jahRequireGraphics( "a draw (vkCmdDraw*)" );   // Jahshaka (ENGINE-UPGRADE-ASYNC stage 2)
        // check, if we deferred pipeline compilation due to the skipped deadline
        if( mPso == nullptr )
            return;

        flushRootLayout();

        VkCommandBuffer cmdBuffer = mDevice->mGraphicsQueue.getCurrentCmdBuffer();
        vkCmdDrawIndirect( cmdBuffer, mIndirectBuffer,
                           reinterpret_cast<VkDeviceSize>( cmd->indirectBufferOffset ), cmd->numDraws,
                           sizeof( CbDrawStrip ) );
    }
    //-------------------------------------------------------------------------
    void VulkanRenderSystem::_renderEmulated( const CbDrawCallIndexed *cmd )
    {
        mDevice->_jahRequireGraphics( "a draw (vkCmdDraw*)" );   // Jahshaka (ENGINE-UPGRADE-ASYNC stage 2)
        // check, if we deferred pipeline compilation due to the skipped deadline
        if( mPso == nullptr )
            return;

        flushRootLayout();

        CbDrawIndexed *drawCmd = reinterpret_cast<CbDrawIndexed *>( mSwIndirectBufferPtr +
                                                                    (size_t)cmd->indirectBufferOffset );

        VkCommandBuffer cmdBuffer = mDevice->mGraphicsQueue.getCurrentCmdBuffer();

        for( uint32 i = cmd->numDraws; i--; )
        {
            vkCmdDrawIndexed( cmdBuffer, drawCmd->primCount, drawCmd->instanceCount,
                              drawCmd->firstVertexIndex, static_cast<int32>( drawCmd->baseVertex ),
                              drawCmd->baseInstance );
            ++drawCmd;
        }
    }
    //-------------------------------------------------------------------------
    void VulkanRenderSystem::_renderEmulated( const CbDrawCallStrip *cmd )
    {
        mDevice->_jahRequireGraphics( "a draw (vkCmdDraw*)" );   // Jahshaka (ENGINE-UPGRADE-ASYNC stage 2)
        // check, if we deferred pipeline compilation due to the skipped deadline
        if( mPso == nullptr )
            return;

        flushRootLayout();

        CbDrawStrip *drawCmd =
            reinterpret_cast<CbDrawStrip *>( mSwIndirectBufferPtr + (size_t)cmd->indirectBufferOffset );

        VkCommandBuffer cmdBuffer = mDevice->mGraphicsQueue.getCurrentCmdBuffer();

        for( uint32 i = cmd->numDraws; i--; )
        {
            vkCmdDraw( cmdBuffer, drawCmd->primCount, drawCmd->instanceCount, drawCmd->firstVertexIndex,
                       drawCmd->baseInstance );
            ++drawCmd;
        }
    }
    //-------------------------------------------------------------------------
    void VulkanRenderSystem::_setRenderOperation( const v1::CbRenderOp *cmd )
    {
        mDevice->_jahRequireGraphics( "a v1 render operation bind" );   // Jahshaka (ENGINE-UPGRADE-ASYNC stage 2)
        VulkanVaoManager *vaoManager = static_cast<VulkanVaoManager *>( mVaoManager );

        VkCommandBuffer cmdBuffer = mDevice->mGraphicsQueue.getCurrentCmdBuffer();

        VkBuffer vulkanVertexBuffers[16];
        VkDeviceSize offsets[16];
        memset( vulkanVertexBuffers, 0, sizeof( vulkanVertexBuffers ) );
        memset( offsets, 0, sizeof( offsets ) );

        size_t maxUsedSlot = 0;
        const v1::VertexBufferBinding::VertexBufferBindingMap &binds =
            cmd->vertexData->vertexBufferBinding->getBindings();
        v1::VertexBufferBinding::VertexBufferBindingMap::const_iterator itor = binds.begin();
        v1::VertexBufferBinding::VertexBufferBindingMap::const_iterator end = binds.end();

        while( itor != end )
        {
            v1::VulkanHardwareVertexBuffer *vulkanBuffer =
                reinterpret_cast<v1::VulkanHardwareVertexBuffer *>( itor->second.get() );

            const size_t slot = itor->first;

            OGRE_ASSERT_LOW( slot < 15u );

            size_t offsetStart;
            vulkanVertexBuffers[slot] = vulkanBuffer->getBufferName( offsetStart );
            offsets[slot] = offsetStart;
#if OGRE_PLATFORM == OGRE_PLATFORM_APPLE_IOS
            offsets[slot] += cmd->vertexData->vertexStart * vulkanBuffer->getVertexSize();
#endif
            ++itor;
            maxUsedSlot = std::max( maxUsedSlot, slot + 1u );
        }

        VulkanBufferInterface *bufIntf =
            static_cast<VulkanBufferInterface *>( vaoManager->getDrawId()->getBufferInterface() );
        vulkanVertexBuffers[maxUsedSlot] = bufIntf->getVboName();
        offsets[maxUsedSlot] = 0;

        vkCmdBindVertexBuffers( cmdBuffer, 0u, (uint32)maxUsedSlot + 1u, vulkanVertexBuffers, offsets );

        if( cmd->indexData )
        {
            size_t offsetStart = 0u;

            v1::VulkanHardwareIndexBuffer *vulkanBuffer =
                static_cast<v1::VulkanHardwareIndexBuffer *>( cmd->indexData->indexBuffer.get() );
            VkIndexType indexType = static_cast<VkIndexType>( vulkanBuffer->getType() );
            VkBuffer indexBuffer = vulkanBuffer->getBufferName( offsetStart );

            vkCmdBindIndexBuffer( cmdBuffer, indexBuffer, offsetStart, indexType );
        }

        mCurrentIndexBuffer = cmd->indexData;
        mCurrentVertexBuffer = cmd->vertexData;
        mCurrentPrimType = std::min( VK_PRIMITIVE_TOPOLOGY_TRIANGLE_STRIP,
                                     static_cast<VkPrimitiveTopology>( cmd->operationType - 1u ) );
    }
    //-------------------------------------------------------------------------
    void VulkanRenderSystem::_render( const v1::CbDrawCallIndexed *cmd )
    {
        mDevice->_jahRequireGraphics( "a draw (vkCmdDraw*)" );   // Jahshaka (ENGINE-UPGRADE-ASYNC stage 2)
        // check, if we deferred pipeline compilation due to the skipped deadline
        if( mPso == nullptr )
            return;

        flushRootLayout();

        VkCommandBuffer cmdBuffer = mDevice->mGraphicsQueue.getCurrentCmdBuffer();
        vkCmdDrawIndexed( cmdBuffer, cmd->primCount, cmd->instanceCount, cmd->firstVertexIndex,
                          (int32_t)mCurrentVertexBuffer->vertexStart, cmd->baseInstance );
    }
    //-------------------------------------------------------------------------
    void VulkanRenderSystem::_render( const v1::CbDrawCallStrip *cmd )
    {
        mDevice->_jahRequireGraphics( "a draw (vkCmdDraw*)" );   // Jahshaka (ENGINE-UPGRADE-ASYNC stage 2)
        // check, if we deferred pipeline compilation due to the skipped deadline
        if( mPso == nullptr )
            return;

        flushRootLayout();

        VkCommandBuffer cmdBuffer = mDevice->mGraphicsQueue.getCurrentCmdBuffer();
        vkCmdDraw( cmdBuffer, cmd->primCount, cmd->instanceCount, cmd->firstVertexIndex,
                   cmd->baseInstance );
    }

    void VulkanRenderSystem::_render( const v1::RenderOperation &op )
    {
        mDevice->_jahRequireGraphics( "a draw (vkCmdDraw*)" );   // Jahshaka (ENGINE-UPGRADE-ASYNC stage 2)
        // check, if we deferred pipeline compilation due to the skipped deadline
        if( mPso == nullptr )
            return;

        flushRootLayout();

        // Call super class.
        RenderSystem::_render( op );

        const size_t numberOfInstances = op.numberOfInstances;

        VkCommandBuffer cmdBuffer = mDevice->mGraphicsQueue.getCurrentCmdBuffer();

        // Render to screen!
        if( op.useIndexes )
        {
            do
            {
                // Update derived depth bias.
                if( mDerivedDepthBias && mCurrentPassIterationNum > 0 )
                {
                    const float biasSign = mReverseDepth ? 1.0f : -1.0f;
                    vkCmdSetDepthBias(
                        cmdBuffer,
                        ( mDerivedDepthBiasBase +
                          mDerivedDepthBiasMultiplier * float( mCurrentPassIterationNum ) ) *
                            biasSign,
                        0.f, mDerivedDepthBiasSlopeScale * biasSign );
                }

                vkCmdDrawIndexed( cmdBuffer, (uint32)mCurrentIndexBuffer->indexCount,
                                  (uint32)numberOfInstances, (uint32)mCurrentIndexBuffer->indexStart,
                                  (int32)mCurrentVertexBuffer->vertexStart, 0u );
            } while( updatePassIterationRenderState() );
        }
        else
        {
            do
            {
                // Update derived depth bias.
                if( mDerivedDepthBias && mCurrentPassIterationNum > 0 )
                {
                    const float biasSign = mReverseDepth ? 1.0f : -1.0f;
                    vkCmdSetDepthBias(
                        cmdBuffer,
                        ( mDerivedDepthBiasBase +
                          mDerivedDepthBiasMultiplier * float( mCurrentPassIterationNum ) ) *
                            biasSign,
                        0.0f, mDerivedDepthBiasSlopeScale * biasSign );
                }

#if OGRE_PLATFORM == OGRE_PLATFORM_APPLE_IOS
                const uint32 vertexStart = 0;
#else
                const uint32 vertexStart = static_cast<uint32>( mCurrentVertexBuffer->vertexStart );
#endif

                vkCmdDraw( cmdBuffer, (uint32)mCurrentVertexBuffer->vertexCount,
                           (uint32)numberOfInstances, vertexStart, 0u );
            } while( updatePassIterationRenderState() );
        }
    }
    //-------------------------------------------------------------------------
    void VulkanRenderSystem::bindGpuProgramParameters( GpuProgramType gptype,
                                                       GpuProgramParametersSharedPtr params,
                                                       uint16 variabilityMask )
    {
        VulkanProgram *shader = 0;
        switch( gptype )
        {
        case GPT_VERTEX_PROGRAM:
            mActiveVertexGpuProgramParameters = params;
            if( mPso )
                shader = static_cast<VulkanProgram *>( mPso->vertexShader->_getBindingDelegate() );
            break;
        case GPT_FRAGMENT_PROGRAM:
            mActiveFragmentGpuProgramParameters = params;
            if( mPso )
                shader = static_cast<VulkanProgram *>( mPso->pixelShader->_getBindingDelegate() );
            break;
        case GPT_GEOMETRY_PROGRAM:
            mActiveGeometryGpuProgramParameters = params;
            if( mPso )
                shader = static_cast<VulkanProgram *>( mPso->geometryShader->_getBindingDelegate() );
            break;
        case GPT_HULL_PROGRAM:
            mActiveTessellationHullGpuProgramParameters = params;
            if( mPso )
                shader =
                    static_cast<VulkanProgram *>( mPso->tesselationHullShader->_getBindingDelegate() );
            break;
        case GPT_DOMAIN_PROGRAM:
            mActiveTessellationDomainGpuProgramParameters = params;
            if( mPso )
                shader =
                    static_cast<VulkanProgram *>( mPso->tesselationDomainShader->_getBindingDelegate() );
            break;
        case GPT_COMPUTE_PROGRAM:
            mActiveComputeGpuProgramParameters = params;
            if( mComputePso )
                shader =
                    static_cast<VulkanProgram *>( mComputePso->computeShader->_getBindingDelegate() );
            break;
        }

        size_t bytesToWrite = shader ? shader->getBufferRequiredSize() : 0;
        if( shader && bytesToWrite > 0 )
        {
            OGRE_ASSERT_LOW(
                mCurrentAutoParamsBufferSpaceLeft % mVaoManager->getConstBufferAlignment() == 0 );

            size_t bytesToWriteAligned =
                alignToNextMultiple<size_t>( bytesToWrite, mVaoManager->getConstBufferAlignment() );
            if( mCurrentAutoParamsBufferSpaceLeft < bytesToWriteAligned )
            {
                if( mAutoParamsBufferIdx >= mAutoParamsBuffer.size() )
                {
                    // Ask for a coherent buffer to avoid excessive flushing. Note: VaoManager may ignore
                    // this request if the GPU can't provide coherent memory and we must flush anyway.
                    ConstBufferPacked *constBuffer = mVaoManager->createConstBuffer(
                        std::max<size_t>( 512u * 1024u, bytesToWriteAligned ),
                        BT_DYNAMIC_PERSISTENT_COHERENT, 0, false );
                    mAutoParamsBuffer.push_back( constBuffer );
                }

                ConstBufferPacked *constBuffer = mAutoParamsBuffer[mAutoParamsBufferIdx];

                // This should be near-impossible to trigger because most Const Buffers are <= 64kb
                // and we reserver 512kb per const buffer. A Low Level Material using a Params buffer
                // with > 64kb is an edge case we don't care handling.
                OGRE_ASSERT_LOW( bytesToWriteAligned <= constBuffer->getTotalSizeBytes() );

                mCurrentAutoParamsBufferPtr =
                    reinterpret_cast<uint8 *>( constBuffer->map( 0, constBuffer->getNumElements() ) );
                mCurrentAutoParamsBufferSpaceLeft = constBuffer->getTotalSizeBytes();

                ++mAutoParamsBufferIdx;
            }

            shader->updateBuffers( params, mCurrentAutoParamsBufferPtr );

            OGRE_ASSERT_HIGH( dynamic_cast<VulkanConstBufferPacked *>(
                mAutoParamsBuffer[mAutoParamsBufferIdx - 1u] ) );

            VulkanConstBufferPacked *constBuffer =
                static_cast<VulkanConstBufferPacked *>( mAutoParamsBuffer[mAutoParamsBufferIdx - 1u] );
            const size_t bindOffset =
                constBuffer->getTotalSizeBytes() - mCurrentAutoParamsBufferSpaceLeft;

            constBuffer->bindAsParamBuffer( gptype, bindOffset, bytesToWrite );

            mCurrentAutoParamsBufferPtr += bytesToWriteAligned;
            mCurrentAutoParamsBufferSpaceLeft -= bytesToWriteAligned;
        }
    }
    //-------------------------------------------------------------------------
    void VulkanRenderSystem::flushBoundGpuProgramParameters(
        const SubmissionType::SubmissionType submissionType )
    {
        bool bWillReuseLastBuffer = false;

        const size_t maxBufferToFlush = mAutoParamsBufferIdx;
        for( size_t i = mFirstUnflushedAutoParamsBuffer; i < maxBufferToFlush; ++i )
        {
            ConstBufferPacked *constBuffer = mAutoParamsBuffer[i];
            if( i + 1u != maxBufferToFlush )
            {
                // Flush whole buffer.
                constBuffer->unmap( UO_KEEP_PERSISTENT );
            }
            else
            {
                // Last buffer. Partial flush.
                const size_t bytesToFlush =
                    constBuffer->getTotalSizeBytes() - mCurrentAutoParamsBufferSpaceLeft;

                constBuffer->unmap( UO_KEEP_PERSISTENT, 0u, bytesToFlush );
                if( submissionType <= SubmissionType::FlushOnly &&
                    mCurrentAutoParamsBufferSpaceLeft >= 4u )
                {
                    // Map again so we can continue from where we left off.

                    // If the assert triggers then getNumElements is not in bytes and our math is wrong.
                    OGRE_ASSERT_LOW( constBuffer->getBytesPerElement() == 1u );
                    constBuffer->regressFrame();
                    mCurrentAutoParamsBufferPtr = reinterpret_cast<uint8 *>(
                        constBuffer->map( bytesToFlush, constBuffer->getNumElements() - bytesToFlush ) );
                    mCurrentAutoParamsBufferSpaceLeft = constBuffer->getNumElements() - bytesToFlush;
                    bWillReuseLastBuffer = true;
                }
                else
                {
                    mCurrentAutoParamsBufferSpaceLeft = 0u;
                    mCurrentAutoParamsBufferPtr = 0;
                }
            }
        }

        if( submissionType >= SubmissionType::NewFrameIdx )
        {
            mAutoParamsBufferIdx = 0u;
            mFirstUnflushedAutoParamsBuffer = 0u;
        }
        else
        {
            // If maxBufferToFlush == 0 then bindGpuProgramParameters() was never called this round
            // and bWillReuseLastBuffer can't be true.
            if( bWillReuseLastBuffer )
                mFirstUnflushedAutoParamsBuffer = maxBufferToFlush - 1u;
            else
                mFirstUnflushedAutoParamsBuffer = maxBufferToFlush;
        }
    }
    //-------------------------------------------------------------------------
    void VulkanRenderSystem::flushPendingNonCoherentFlushes(
        const SubmissionType::SubmissionType submissionType )
    {
        flushBoundGpuProgramParameters( submissionType );
    }
    //-------------------------------------------------------------------------
    void VulkanRenderSystem::bindGpuProgramPassIterationParameters( GpuProgramType gptype ) {}
    //-------------------------------------------------------------------------
    void VulkanRenderSystem::clearFrameBuffer( RenderPassDescriptor *renderPassDesc,
                                               TextureGpu *anyTarget, uint8 mipLevel )
    {
        Vector4 fullVp( 0, 0, 1, 1 );
        beginRenderPassDescriptor( renderPassDesc, anyTarget, mipLevel,  //
                                   &fullVp, &fullVp, 1u, false, false );
        executeRenderPassDescriptorDelayedActions();
    }
    //-------------------------------------------------------------------------
    Real VulkanRenderSystem::getHorizontalTexelOffset() { return 0.0f; }
    //-------------------------------------------------------------------------
    Real VulkanRenderSystem::getVerticalTexelOffset() { return 0.0f; }
    //-------------------------------------------------------------------------
    Real VulkanRenderSystem::getMinimumDepthInputValue() { return 0.0f; }
    //-------------------------------------------------------------------------
    Real VulkanRenderSystem::getMaximumDepthInputValue() { return 1.0f; }
    //-------------------------------------------------------------------------
    void VulkanRenderSystem::preExtraThreadsStarted() {}
    //-------------------------------------------------------------------------
    void VulkanRenderSystem::postExtraThreadsStarted() {}
    //-------------------------------------------------------------------------
    void VulkanRenderSystem::registerThread() {}
    //-------------------------------------------------------------------------
    void VulkanRenderSystem::unregisterThread() {}
    //-------------------------------------------------------------------------
    const PixelFormatToShaderType *VulkanRenderSystem::getPixelFormatToShaderType() const
    {
        return &mPixelFormatToShaderType;
    }
    //-------------------------------------------------------------------------
    void VulkanRenderSystem::flushCommands()
    {
        mDevice->commitAndNextCommandBuffer( SubmissionType::FlushOnly );
    }
    //-------------------------------------------------------------------------
    void VulkanRenderSystem::beginProfileEvent( const String &eventName ) {}
    //-------------------------------------------------------------------------
    void VulkanRenderSystem::endProfileEvent() {}
    //-------------------------------------------------------------------------
    void VulkanRenderSystem::markProfileEvent( const String &event ) {}
    //-------------------------------------------------------------------------
    void VulkanRenderSystem::debugAnnotationPush( const String &event )
    {
        // Jahshaka (ENGINE-UPGRADE-ASYNC stage 0): compiled in at every debug mode. The
        // function pointer is loaded only at OGRE_DEBUG_MODE >= MEDIUM or under the runtime
        // switch (VulkanInstance::jahPassLabelsRequested), so off it is this one test.
        if( !mInstance->CmdBeginDebugUtilsLabelEXT )
            return;  // VK_EXT_debug_utils not available
        VkCommandBuffer cmdBuffer = mDevice->_jahRecordQueue().getCurrentCmdBuffer();
        VkDebugUtilsLabelEXT markerInfo;
        makeVkStruct( markerInfo, VK_STRUCTURE_TYPE_DEBUG_UTILS_LABEL_EXT );
        markerInfo.pLabelName = event.c_str();
        mInstance->CmdBeginDebugUtilsLabelEXT( cmdBuffer, &markerInfo );
    }
    //-------------------------------------------------------------------------
    void VulkanRenderSystem::debugAnnotationPop()
    {
        if( !mInstance->CmdEndDebugUtilsLabelEXT )
            return;  // VK_EXT_debug_utils not available
        VkCommandBuffer cmdBuffer = mDevice->_jahRecordQueue().getCurrentCmdBuffer();
        mInstance->CmdEndDebugUtilsLabelEXT( cmdBuffer );
    }
    //-------------------------------------------------------------------------
    // JAHSHAKA fork 1a81f866a+1bccc3f93 (was 0027): the GPU timestamp half of these hooks. Upstream
    // leaves all four empty on Vulkan, so nothing in this render system can say
    // what the GPU spent on a pass. See OgreVulkanRenderSystem.h for the design
    // and for why every line of it is behind JAH_GPU_TIMESTAMPS.
    //-------------------------------------------------------------------------
    void VulkanRenderSystem::initGPUProfiling()
    {
#ifdef JAH_GPU_TIMESTAMPS
        if( mJahGpuProfiling || !mDevice )
            return;

        VkPhysicalDeviceProperties props;
        vkGetPhysicalDeviceProperties( mDevice->mPhysicalDevice, &props );
        // timestampPeriod == 0 means the device cannot do timestamps at all;
        // timestampValidBits == 0 on the queue family means this queue cannot.
        if( props.limits.timestampPeriod <= 0.0f )
            return;
        uint32 numFamilies = 0u;
        vkGetPhysicalDeviceQueueFamilyProperties( mDevice->mPhysicalDevice, &numFamilies, 0 );
        FastArray<VkQueueFamilyProperties> families;
        families.resize( numFamilies );
        vkGetPhysicalDeviceQueueFamilyProperties( mDevice->mPhysicalDevice, &numFamilies,
                                                  families.begin() );
        const uint32 familyIdx = mDevice->mGraphicsQueue.getFamilyIdx();
        if( familyIdx >= numFamilies || families[familyIdx].timestampValidBits == 0u )
            return;

        // The first pool is created here (a device that refuses one refuses
        // the feature); the rest on demand in jahGpuFrameBegin.
        VkQueryPoolCreateInfo poolCi;
        makeVkStruct( poolCi, VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO );
        poolCi.queryType = VK_QUERY_TYPE_TIMESTAMP;
        poolCi.queryCount = kJahMaxGpuQueries;
        JahGpuPool first;
        first.pool = 0;
        if( vkCreateQueryPool( mDevice->mDevice, &poolCi, 0, &first.pool ) != VK_SUCCESS )
            return;
        mJahPools.clear();
        mJahPending.clear();
        mJahFree.clear();
        mJahParked.clear();
        mJahPools.push_back( first );
        mJahTimestampPeriodNs = props.limits.timestampPeriod;
        mJahTimestampBased = false;
        // The first pool is unreset: it is written only after the first
        // jahGpuFrameBegin, which resets it from the free list.
        mJahFree.push_back( 0u );
        mJahPoolIdx = 0xFFFFFFFFu;
        mJahNextQuery = 0u;
        mJahOverflowed = 0u;
        mJahOverflowedLastFrame = 0u;
        mJahSampleStack.clear();
        mJahResults.clear();
        mJahOpenFlushes.clear();
        mJahBubbleResults.clear();
        mJahGpuProfiling = true;
#endif
    }
    //-------------------------------------------------------------------------
    void VulkanRenderSystem::deinitGPUProfiling()
    {
#ifdef JAH_GPU_TIMESTAMPS
        if( !mJahGpuProfiling )
            return;
        mJahGpuProfiling = false;
        // The pools may still be referenced by command buffers in flight.
        mDevice->stall();
        for( size_t i = 0u; i < mJahPools.size(); ++i )
        {
            if( mJahPools[i].pool )
                vkDestroyQueryPool( mDevice->mDevice, mJahPools[i].pool, 0 );
        }
        mJahPools.clear();
        mJahPending.clear();
        mJahFree.clear();
        mJahParked.clear();
        mJahPoolIdx = 0xFFFFFFFFu;
        mJahSampleStack.clear();
        mJahResults.clear();
        mJahOpenFlushes.clear();
        mJahBubbleResults.clear();
#endif
    }
    //-------------------------------------------------------------------------
    void VulkanRenderSystem::beginGPUSampleProfile( const String &name, uint32 *hashCache )
    {
#ifdef JAH_GPU_TIMESTAMPS
        if( !mJahGpuProfiling )
            return;
        // Two queries per sample (begin, end). OUT OF ROOM (or no pool open —
        // a sample before the host's first frame): push a SENTINEL and return.
        // Returning without pushing was a real mis-attribution bug: the stack
        // is how `end` finds its own sample, so a bare return made the
        // matching `end` pop the ENCLOSING sample, write that sample's end
        // timestamp at the wrong point in the frame and file it as complete.
        // A sentinel keeps the nesting honest; the sample is reported LOST
        // (a negative time) when its pool resolves.
        // Reachable: three shadowed point lamps inside one probe capture is
        // 6 faces x 22 passes before the view and the planar arms are counted.
        JahGpuSample sample;
        sample.hash = hashCache ? *hashCache : 0u;
        sample.queue = 0;
        // Jahshaka (ENGINE-UPGRADE-ASYNC stage 2): inside an async compute bracket the sample is
        // timed on the compute queue -- when its family has timestamps; else it is LOST.
        const bool bNoTimestampsHere = &mDevice->_jahRecordQueue() != &mDevice->mGraphicsQueue &&
                                       !mDevice->mAsyncCompute->hasTimestamps();
        if( bNoTimestampsHere || mJahPoolIdx >= mJahPools.size() ||
            mJahNextQuery + 2u > kJahMaxGpuQueries )
        {
            sample.query = kJahOverflowQuery;
            ++mJahOverflowed;
            mJahSampleStack.push_back( sample );
            return;
        }
        sample.query = mJahNextQuery;
        sample.queue = &mDevice->_jahRecordQueue();
        mJahNextQuery += 2u;
        // A timestamp write is legal inside a render pass, which is where most
        // of these land.
        vkCmdWriteTimestamp( mDevice->_jahRecordQueue().getCurrentCmdBuffer(),
                             VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, mJahPools[mJahPoolIdx].pool,
                             sample.query );
        mJahSampleStack.push_back( sample );
#else
        (void)name;
        (void)hashCache;
#endif
    }
    //-------------------------------------------------------------------------
    void VulkanRenderSystem::endGPUSampleProfile( const String &name )
    {
#ifdef JAH_GPU_TIMESTAMPS
        if( !mJahGpuProfiling || mJahSampleStack.empty() )
            return;
        const JahGpuSample sample = mJahSampleStack.back();
        mJahSampleStack.pop_back();
        if( sample.query == kJahOverflowQuery )
        {
            // The sentinel: no query was ever written for it. It is reported
            // lost with the pool it would have been in (or at once, if none).
            // With no pool open (a sample before the host's first frame, or after a
            // failed vkCreateQueryPool with an empty free list) the answer is PARKED:
            // mJahResults is cleared at the next JahGpuFrameBegin before the host reads
            // it, so an answer written there now would be lost and the host's frame
            // would wait for it until it aged out.
            if( mJahPoolIdx < mJahPools.size() )
                mJahPools[mJahPoolIdx].lost.push_back( sample.hash );
            else
                mJahParked.push_back( sample.hash );
            return;
        }
        vkCmdWriteTimestamp( mDevice->_jahRecordQueue().getCurrentCmdBuffer(),
                             VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, mJahPools[mJahPoolIdx].pool,
                             sample.query + 1u );
        mJahPools[mJahPoolIdx].samples.push_back( sample );
#else
        (void)name;
#endif
    }
#ifdef JAH_GPU_TIMESTAMPS
    //-------------------------------------------------------------------------
    bool VulkanRenderSystem::jahGpuResolvePool( JahGpuPool &p, bool force )
    {
        bool anyBubblePair = false;
        for( size_t i = 0u; i < p.bubbles.size(); ++i )
            anyBubblePair = anyBubblePair || p.bubbles[i].complete;
        if( ( !p.samples.empty() || anyBubblePair ) && !force )
        {
            uint32 highest = 0u;
            for( size_t i = 0u; i < p.samples.size(); ++i )
                highest = std::max( highest, p.samples[i].query + 2u );
            for( size_t i = 0u; i < p.bubbles.size(); ++i )
            {
                if( p.bubbles[i].complete )
                    highest = std::max( highest, p.bubbles[i].query + 2u );
            }
            // Sized to what was actually written, not to the pool.
            mJahRawResults.resize( (size_t)highest * 2u );
            uint64 *raw = mJahRawResults.begin();
            // NON-BLOCKING: WITH_AVAILABILITY gives a third word per query that
            // is zero while the GPU has not written it.
            const VkResult res = vkGetQueryPoolResults(
                mDevice->mDevice, p.pool, 0u, highest, (size_t)highest * 2u * sizeof( uint64 ),
                raw, 2u * sizeof( uint64 ),
                VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WITH_AVAILABILITY_BIT );
            if( res != VK_SUCCESS && res != VK_NOT_READY )
                return false;
            for( size_t i = 0u; i < p.samples.size(); ++i )
            {
                const uint64 *b = raw + (size_t)p.samples[i].query * 2u;
                const uint64 *e = raw + (size_t)( p.samples[i].query + 1u ) * 2u;
                if( b[1] == 0u || e[1] == 0u )
                    return false;   // still in flight: the whole pool waits
            }
            for( size_t i = 0u; i < p.bubbles.size(); ++i )
            {
                if( !p.bubbles[i].complete )
                    continue;
                const uint64 *t0 = raw + (size_t)p.bubbles[i].query * 2u;
                const uint64 *t1 = raw + (size_t)( p.bubbles[i].query + 1u ) * 2u;
                if( t0[1] == 0u || t1[1] == 0u )
                    return false;
            }
            for( size_t i = 0u; i < p.samples.size(); ++i )
            {
                const uint64 *b = raw + (size_t)p.samples[i].query * 2u;
                const uint64 *e = raw + (size_t)( p.samples[i].query + 1u ) * 2u;
                // A wrapped counter has no time; it is reported, not dropped. The begin rides with it: the host's
                // own time of a row is its span less the union of its children's intervals. The begin is counted
                // in TICKS from a base before it becomes ms: the raw tick is epoch-sized (REDS-C's final read).
                const float ms = e[0] < b[0] ? -1.0f
                                             : float( double( e[0] - b[0] ) *
                                                      double( mJahTimestampPeriodNs ) * 1e-6 );
                if( !mJahTimestampBased )
                {
                    mJahTimestampBase = b[0];
                    mJahTimestampBased = true;
                }
                const JahGpuSampleResult r = {
                    p.samples[i].hash, ms,
                    double( int64( b[0] - mJahTimestampBase ) ) * double( mJahTimestampPeriodNs ) * 1e-6 };
                mJahResults.push_back( r );
            }
            for( size_t i = 0u; i < p.bubbles.size(); ++i )
            {
                const JahGpuBubble &bb = p.bubbles[i];
                float ms = -1.0f;   // a pair never completed: LOST, never 0
                if( bb.complete )
                {
                    const uint64 t0 = raw[(size_t)bb.query * 2u];
                    const uint64 t1 = raw[(size_t)( bb.query + 1u ) * 2u];
                    // THE IDLE IS max( 0, t1 - t0 ), NEVER NEGATIVE. t0 is BOTTOM_OF_PIPE: written
                    // once every command of the flushed buffer has completed. t1 is TOP_OF_PIPE:
                    // written as soon as the next buffer's first command is reached, which the GPU
                    // may do BEFORE the flushed buffer has drained (consecutive submissions on one
                    // queue overlap unless a semaphore or a barrier orders them). Then t1 < t0:
                    // the queue never ran dry, the idle is 0. (A semaphore wait of the next buffer
                    // at a later stage holds its work, not its TOP_OF_PIPE: that is a dependency
                    // on other work, not the submission's bubble.)
                    ms = t1 > t0 ? float( double( t1 - t0 ) * double( mJahTimestampPeriodNs ) * 1e-6 )
                                 : 0.0f;
                }
                for( size_t h = 0u; h < bb.hashes.size(); ++h )
                    mJahBubbleResults.push_back( std::pair<uint32, float>( bb.hashes[h], ms ) );
            }
        }
        else
        {
            // FORCED (a pool unanswered for kJahMaxPendingPools frames): every
            // sample in it is reported lost rather than kept waiting forever.
            for( size_t i = 0u; i < p.samples.size(); ++i )
            {
                const JahGpuSampleResult r = { p.samples[i].hash, -1.0f, 0.0 };
                mJahResults.push_back( r );
            }
            for( size_t i = 0u; i < p.bubbles.size(); ++i )
            {
                for( size_t h = 0u; h < p.bubbles[i].hashes.size(); ++h )
                    mJahBubbleResults.push_back( std::pair<uint32, float>( p.bubbles[i].hashes[h], -1.0f ) );
            }
        }
        for( size_t i = 0u; i < p.lost.size(); ++i )
        {
            const JahGpuSampleResult r = { p.lost[i], -1.0f, 0.0 };
            mJahResults.push_back( r );
        }
        p.samples.clear();
        p.lost.clear();
        p.bubbles.clear();
        return true;
    }
    //-------------------------------------------------------------------------
    void VulkanRenderSystem::_jahGpuFlushEnd( VulkanQueue &queue, VkCommandBuffer cmd, bool canWrite )
    {
        if( !mJahGpuProfiling || mJahSampleStack.empty() || !cmd )
            return;
        JahGpuBubble bubble;
        bubble.query = kJahOverflowQuery;
        bubble.complete = false;
        for( size_t i = 0u; i < mJahSampleStack.size(); ++i )
        {
            if( mJahSampleStack[i].queue == &queue )
                bubble.hashes.push_back( mJahSampleStack[i].hash );
        }
        if( bubble.hashes.empty() )
            return;   // nothing open on this queue: nothing written
        if( mJahPoolIdx >= mJahPools.size() )
            return;   // no pool open: no sample with a query can be open either (frame begin clears both)
        JahGpuPool &pool = mJahPools[mJahPoolIdx];
        if( canWrite && mJahNextQuery + 2u <= kJahMaxGpuQueries )
        {
            bubble.query = mJahNextQuery;
            mJahNextQuery += 2u;
            // After the buffer's encoders end, so BOTTOM_OF_PIPE follows its render pass's stores.
            queue.endAllEncoders();
            vkCmdWriteTimestamp( cmd, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, pool.pool, bubble.query );
            JahGpuOpenFlush open;
            open.queue = &queue;
            open.pool = mJahPoolIdx;
            open.bubble = uint32( pool.bubbles.size() );
            mJahOpenFlushes.push_back( open );
        }
        else
        {
            ++mJahOverflowed;   // the capture's numbers are incomplete: said, never hidden
        }
        pool.bubbles.push_back( bubble );
    }
    //-------------------------------------------------------------------------
    void VulkanRenderSystem::_jahGpuFlushNext( const VulkanQueue &queue, VkCommandBuffer cmd )
    {
        for( size_t i = 0u; i < mJahOpenFlushes.size(); ++i )
        {
            if( mJahOpenFlushes[i].queue != &queue )
                continue;
            const JahGpuOpenFlush open = mJahOpenFlushes[i];
            mJahOpenFlushes.erase( mJahOpenFlushes.begin() + (ptrdiff_t)i );
            // The same pool only: a pool turned over since phase 0 is no longer this frame's
            // (its reset is recorded): the pair stays incomplete and its pool reports it LOST.
            if( !cmd || open.pool != mJahPoolIdx || open.pool >= mJahPools.size() )
                return;
            JahGpuPool &pool = mJahPools[open.pool];
            if( open.bubble >= pool.bubbles.size() )
                return;
            JahGpuBubble &bb = pool.bubbles[open.bubble];
            vkCmdWriteTimestamp( cmd, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, pool.pool, bb.query + 1u );
            bb.complete = true;
            return;
        }
    }
    //-------------------------------------------------------------------------
    void VulkanRenderSystem::jahGpuFrameBegin()
    {
        // Jahshaka (ENGINE-UPGRADE-ASYNC, W3): the frame top, before anything records -- a
        // bracket a throw left open is closed here (see _closeLeakedBracket).
        if( mDevice->mAsyncCompute )
            mDevice->mAsyncCompute->_closeLeakedBracket( "the frame's top (jahGpuFrameBegin)" );
        if( !mJahGpuProfiling )
            return;
        // Any sample left open by a frame that threw would corrupt the next
        // one's nesting.
        mJahSampleStack.clear();
        mJahResults.clear();
        mJahBubbleResults.clear();
        // A phase 0 whose next buffer never opened in its frame: its pair stays incomplete (LOST).
        mJahOpenFlushes.clear();
        // The answers parked while no pool was open go out with this resolve.
        for( size_t i = 0u; i < mJahParked.size(); ++i )
        {
            const JahGpuSampleResult r = { mJahParked[i], -1.0f, 0.0 };
            mJahResults.push_back( r );
        }
        mJahParked.clear();

        // The pool the frame that just ended wrote joins the waiting list.
        if( mJahPoolIdx < mJahPools.size() )
            mJahPending.push_back( mJahPoolIdx );
        mJahPoolIdx = 0xFFFFFFFFu;

        // OLDEST FIRST, and stop at the first pool still in flight (the GPU
        // finishes in submission order). A pool left waiting for
        // kJahMaxPendingPools newer frames is resolved as lost.
        size_t resolved = 0u;
        while( resolved < mJahPending.size() )
        {
            JahGpuPool &p = mJahPools[mJahPending[resolved]];
            const bool force = mJahPending.size() - resolved > kJahMaxPendingPools;
            if( !jahGpuResolvePool( p, force ) )
                break;
            mJahFree.push_back( mJahPending[resolved] );
            ++resolved;
        }
        mJahPending.erase( mJahPending.begin(), mJahPending.begin() + (ptrdiff_t)resolved );

        // The new frame's pool: a free one, or a new one.
        if( mJahFree.empty() )
        {
            VkQueryPoolCreateInfo poolCi;
            makeVkStruct( poolCi, VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO );
            poolCi.queryType = VK_QUERY_TYPE_TIMESTAMP;
            poolCi.queryCount = kJahMaxGpuQueries;
            JahGpuPool fresh;
            fresh.pool = 0;
            if( vkCreateQueryPool( mDevice->mDevice, &poolCi, 0, &fresh.pool ) == VK_SUCCESS )
            {
                mJahPools.push_back( fresh );
                mJahFree.push_back( uint32( mJahPools.size() - 1u ) );
            }
        }
        if( !mJahFree.empty() )
        {
            mJahPoolIdx = mJahFree.back();
            mJahFree.pop_back();
            // THE RESET MUST BE OUTSIDE EVERY ENCODER (a render pass cannot
            // contain vkCmdResetQueryPool). This is the one call the host makes
            // at the top of the frame, before any workspace updates, so ending
            // the encoders here costs nothing: there is nothing open yet in a
            // normal frame.
            mDevice->mGraphicsQueue.endAllEncoders();
            vkCmdResetQueryPool( mDevice->mGraphicsQueue.getCurrentCmdBuffer(),
                                 mJahPools[mJahPoolIdx].pool, 0u, kJahMaxGpuQueries );
        }
        mJahNextQuery = 0u;
        mJahOverflowedLastFrame = mJahOverflowed;
        mJahOverflowed = 0u;
    }
#endif
    //-------------------------------------------------------------------------
    void VulkanRenderSystem::endGpuDebuggerFrameCapture( Window *window, const bool bDiscard )
    {
        if( mRenderDocApi && !bDiscard )
            mDevice->commitAndNextCommandBuffer( SubmissionType::FlushOnly );
        RenderSystem::endGpuDebuggerFrameCapture( window, bDiscard );
    }
    //-------------------------------------------------------------------------
    void VulkanRenderSystem::getCustomAttribute( const String &name, void *pData )
    {
        if( name == "VkInstance" )
        {
            *(VkInstance *)pData = mDevice->mInstance->mVkInstance;
            return;
        }
        else if( name == "VkPhysicalDevice" )
        {
            *(VkPhysicalDevice *)pData = mDevice->mPhysicalDevice;
            return;
        }
        else if( name == "VulkanDevice" )
        {
            *(VulkanDevice **)pData = mDevice;
            return;
        }
        else if( name == "VkDevice" )
        {
            *(VkDevice *)pData = mDevice->mDevice;
            return;
        }
        else if( name == "mPresentQueue" )
        {
            *(VkQueue *)pData = mDevice->mPresentQueue;
            return;
        }
        else if( name == "VulkanQueue" )
        {
            *(VulkanQueue **)pData = &mDevice->mGraphicsQueue;
            return;
        }
#ifdef JAH_GPU_TIMESTAMPS
        // JAHSHAKA fork 1a81f866a+1bccc3f93 (was 0027) — the readback channel for the GPU timestamps
        // above. getCustomAttribute is used rather than new virtuals so the
        // patch adds NO OgreMain ABI surface, and the names simply do not exist
        // in a build without the define: the host asks for "JahGpuTimestamps",
        // catches the exception, and reports gpuCompiled = false.
        else if( name == "JahGpuTimestamps" )
        {
            // "was this render system built with timestamp support, and did the
            // device accept it" — the runtime half of the answer is whether a
            // pool exists, i.e. whether initGPUProfiling succeeded.
            *(bool *)pData = mJahGpuProfiling;
            return;
        }
        else if( name == "JahGpuQueryPools" )
        {
            // How many query pools exist now (created on demand, one per frame
            // the GPU still holds; 0 outside a capture).
            *(uint32 *)pData = (uint32)mJahPools.size();
            return;
        }
        else if( name == "JahGpuFrameBegin" )
        {
            jahGpuFrameBegin();
            return;
        }
        else if( name == "JahQueueCounters" )
        {
            // Jahshaka (PHOTON-7's walk hitch): the graphics queue's mid-frame submissions
            // (VulkanQueue::JahQueueCounter), as a pointer to the live array.
            *(const uint64 **)pData = VulkanQueue::msJahCounters;
            return;
        }
        else if( name == "JahStagingCounters" )
        {
            // Jahshaka (PHOTON-7's walk hitch): the upload staging's cumulative events
            // (VulkanStagingBuffer::JahStagingCounter), as a pointer to the live array.
            *(const uint64 **)pData = VulkanStagingBuffer::msJahCounters;
            return;
        }
        else if( name == "JahGpuSamplesTruncated" )
        {
            // How many samples the LAST completed frame could not record
            // because the query pool was full. Non-zero means a capture's GPU
            // numbers are incomplete, and the host says so rather than letting
            // analysis read a partial frame as a whole one.
            *(uint32 *)pData = mJahOverflowedLastFrame;
            return;
        }
        else if( name == "JahGpuSampleResults" )
        {
            // (sample id, milliseconds, begin) for every pool that resolved at
            // the last JahGpuFrameBegin — each sample exactly once; a NEGATIVE
            // time is a sample that will never have one (no room, a wrapped
            // counter, a pool lost). Appended, never cleared, so one caller can
            // drain several.
            std::vector<JahGpuSampleResult> *out = (std::vector<JahGpuSampleResult> *)pData;
            out->insert( out->end(), mJahResults.begin(), mJahResults.end() );
            mJahResults.clear();
            return;
        }
        else if( name == "JahGpuBubbleResults" )
        {
            // Jahshaka (PHOTON-7 stage 10, urgent #64): (sample id, milliseconds) for every
            // FLUSH's bubble that resolved at the last JahGpuFrameBegin, one pair per sample open
            // across the flush (a sample across two flushes has two). A NEGATIVE time is a bubble
            // that will never be known (no room, a blocked queue, a pair never completed, a pool
            // lost). A sample no flush crossed has none: its bubble is exactly 0. Read it BEFORE
            // JahGpuSampleResults (the same pools resolve both). Appended, never cleared.
            std::vector<std::pair<uint32, float> > *out =
                (std::vector<std::pair<uint32, float> > *)pData;
            out->insert( out->end(), mJahBubbleResults.begin(), mJahBubbleResults.end() );
            mJahBubbleResults.clear();
            return;
        }
#endif

        OGRE_EXCEPT( Exception::ERR_INVALIDPARAMS, "Attribute not found: " + name,
                     "VulkanRenderSystem::getCustomAttribute" );
    }
    //-------------------------------------------------------------------------
    void VulkanRenderSystem::setClipPlanesImpl( const PlaneList &clipPlanes ) {}
    //-------------------------------------------------------------------------
    void VulkanRenderSystem::initialiseFromRenderSystemCapabilities( RenderSystemCapabilities *caps,
                                                                     Window *primary )
    {
        mShaderManager = OGRE_NEW VulkanGpuProgramManager( mDevice );
        mVulkanProgramFactory0 = OGRE_NEW VulkanProgramFactory( mDevice, "glslvk", true );
        mVulkanProgramFactory1 = OGRE_NEW VulkanProgramFactory( mDevice, "glsl", false );
        mVulkanProgramFactory2 = OGRE_NEW VulkanProgramFactory( mDevice, "hlslvk", false );
        mVulkanProgramFactory3 = OGRE_NEW VulkanProgramFactory( mDevice, "hlsl", false );

        HighLevelGpuProgramManager::getSingleton().addFactory( mVulkanProgramFactory0 );
        // HighLevelGpuProgramManager::getSingleton().addFactory( mVulkanProgramFactory1 );
        HighLevelGpuProgramManager::getSingleton().addFactory( mVulkanProgramFactory2 );
        // HighLevelGpuProgramManager::getSingleton().addFactory( mVulkanProgramFactory3 );

        mCache = OGRE_NEW VulkanCache( mDevice );

        Log *defaultLog = LogManager::getSingleton().getDefaultLog();
        if( defaultLog )
        {
            caps->log( defaultLog );
            defaultLog->logMessage( " * Using Reverse Z: " +
                                    StringConverter::toString( mReverseDepth, true ) );
        }
    }
    //-------------------------------------------------------------------------
    void VulkanRenderSystem::beginRenderPassDescriptor( RenderPassDescriptor *desc,
                                                        TextureGpu *anyTarget, uint8 mipLevel,
                                                        const Vector4 *viewportSizes,
                                                        const Vector4 *scissors, uint32 numViewports,
                                                        bool overlaysEnabled, bool warnIfRtvWasFlushed )
    {
        mDevice->_jahRequireGraphics( "a render pass (beginRenderPassDescriptor)" );   // Jahshaka (ENGINE-UPGRADE-ASYNC stage 2)
        if( desc->mInformationOnly && desc->hasSameAttachments( mCurrentRenderPassDescriptor ) )
            return;

        const bool mDebugSubmissionValidationLayers = false;
        if( mDebugSubmissionValidationLayers )
        {
            // If we get a validation layer here; then the error was generated by the
            // Pass that last called beginRenderPassDescriptor (i.e. not this one)
            endRenderPassDescriptor( false );
            mDevice->commitAndNextCommandBuffer( SubmissionType::FlushOnly );
        }

        const int oldWidth = mCurrentRenderViewport[0].getActualWidth();
        const int oldHeight = mCurrentRenderViewport[0].getActualHeight();
        const int oldX = mCurrentRenderViewport[0].getActualLeft();
        const int oldY = mCurrentRenderViewport[0].getActualTop();
#if OGRE_NO_VIEWPORT_ORIENTATIONMODE == 0
        const OrientationMode oldOrientationMode =
            mCurrentRenderViewport[0].getCurrentTarget()
                ? mCurrentRenderViewport[0].getCurrentTarget()->getOrientationMode()
                : OR_DEGREE_0;
#endif

        VulkanRenderPassDescriptor *currPassDesc =
            static_cast<VulkanRenderPassDescriptor *>( mCurrentRenderPassDescriptor );

        RenderSystem::beginRenderPassDescriptor( desc, anyTarget, mipLevel, viewportSizes, scissors,
                                                 numViewports, overlaysEnabled, warnIfRtvWasFlushed );

        // Calculate the new "lower-left" corner of the viewport to compare with the old one
        const int w = mCurrentRenderViewport[0].getActualWidth();
        const int h = mCurrentRenderViewport[0].getActualHeight();
        const int x = mCurrentRenderViewport[0].getActualLeft();
        const int y = mCurrentRenderViewport[0].getActualTop();
#if OGRE_NO_VIEWPORT_ORIENTATIONMODE == 0
        const OrientationMode orientationMode =
            mCurrentRenderViewport[0].getCurrentTarget()->getOrientationMode();
#endif

        const bool vpChanged = oldX != x || oldY != y || oldWidth != w || oldHeight != h ||
                               numViewports > 1u
#if OGRE_NO_VIEWPORT_ORIENTATIONMODE == 0
                               || oldOrientationMode != orientationMode
#endif
            ;

        VulkanRenderPassDescriptor *newPassDesc = static_cast<VulkanRenderPassDescriptor *>( desc );

        // Determine whether:
        //  1. We need to store current active RenderPassDescriptor
        //  2. We need to perform clears when loading the new RenderPassDescriptor
        uint32 entriesToFlush = 0;
        if( currPassDesc )
        {
            entriesToFlush = currPassDesc->willSwitchTo( newPassDesc, warnIfRtvWasFlushed );

            if( entriesToFlush != 0 )
                currPassDesc->performStoreActions( false );

            // If rendering was interrupted but we're still rendering to the same
            // RTT, willSwitchTo will have returned 0 and thus we won't perform
            // the necessary load actions.
            // If RTTs were different, we need to have performStoreActions
            // called by now (i.e. to emulate StoreAndResolve)
            if( mInterruptedRenderCommandEncoder )
            {
                entriesToFlush = RenderPassDescriptor::All;
                if( warnIfRtvWasFlushed )
                    newPassDesc->checkWarnIfRtvWasFlushed( entriesToFlush );
            }
        }
        else
        {
            entriesToFlush = RenderPassDescriptor::All;
        }

        mEntriesToFlush = entriesToFlush;
        mVpChanged = vpChanged;
        mInterruptedRenderCommandEncoder = false;
    }
    //-------------------------------------------------------------------------
    void VulkanRenderSystem::executeRenderPassDescriptorDelayedActions()
    {
        executeRenderPassDescriptorDelayedActions( true );
    }
    //-------------------------------------------------------------------------
    void VulkanRenderSystem::executeRenderPassDescriptorDelayedActions( bool officialCall )
    {
        mDevice->_jahRequireGraphics( "a render pass (vkCmdBeginRenderPass)" );   // Jahshaka (ENGINE-UPGRADE-ASYNC stage 2)
        if( officialCall )
            mInterruptedRenderCommandEncoder = false;

        const bool wasGraphicsOpen =
            mDevice->mGraphicsQueue.getEncoderState() != VulkanQueue::EncoderGraphicsOpen;

        if( mEntriesToFlush )
        {
            mDevice->mGraphicsQueue.endAllEncoders( false );

            VulkanRenderPassDescriptor *newPassDesc =
                static_cast<VulkanRenderPassDescriptor *>( mCurrentRenderPassDescriptor );

            newPassDesc->performLoadActions( mInterruptedRenderCommandEncoder );
        }

        // This is a new command buffer / encoder. State needs to be set again
        if( mEntriesToFlush || !wasGraphicsOpen )
        {
            mDevice->mGraphicsQueue.getGraphicsEncoder();

            VulkanVaoManager *vaoManager = static_cast<VulkanVaoManager *>( mVaoManager );
            vaoManager->bindDrawIdVertexBuffer( mDevice->mGraphicsQueue.getCurrentCmdBuffer() );

            if( mStencilEnabled )
            {
                vkCmdSetStencilReference( mDevice->mGraphicsQueue.getCurrentCmdBuffer(),
                                          VK_STENCIL_FACE_FRONT_AND_BACK, mStencilRefValue );
            }

            mVpChanged = true;
            mInterruptedRenderCommandEncoder = false;
        }

        flushUAVs();

        const uint32 numViewports = mMaxBoundViewports;

        // If we flushed, viewport and scissor settings got reset.
        if( mVpChanged || numViewports > 1u )
        {
            VkViewport vkVp[16];
            for( size_t i = 0; i < numViewports; ++i )
            {
                vkVp[i].x = (float)mCurrentRenderViewport[i].getActualLeft();
                vkVp[i].y = (float)mCurrentRenderViewport[i].getActualTop();
                vkVp[i].width = (float)mCurrentRenderViewport[i].getActualWidth();
                vkVp[i].height = (float)mCurrentRenderViewport[i].getActualHeight();
                vkVp[i].minDepth = 0;
                vkVp[i].maxDepth = 1;

#if OGRE_NO_VIEWPORT_ORIENTATIONMODE == 0
                if( mCurrentRenderViewport[i].getCurrentTarget()->getOrientationMode() & 0x01 )
                {
                    std::swap( vkVp[i].x, vkVp[i].y );
                    std::swap( vkVp[i].width, vkVp[i].height );
                }
#endif
            }

            vkCmdSetViewport( mDevice->mGraphicsQueue.getCurrentCmdBuffer(), 0u, numViewports, vkVp );
        }

        if( mVpChanged || numViewports > 1u )
        {
            VkRect2D scissorRect[16];
            for( size_t i = 0; i < numViewports; ++i )
            {
                scissorRect[i].offset.x = mCurrentRenderViewport[i].getScissorActualLeft();
                scissorRect[i].offset.y = mCurrentRenderViewport[i].getScissorActualTop();
                scissorRect[i].extent.width =
                    static_cast<uint32>( mCurrentRenderViewport[i].getScissorActualWidth() );
                scissorRect[i].extent.height =
                    static_cast<uint32>( mCurrentRenderViewport[i].getScissorActualHeight() );
#if OGRE_NO_VIEWPORT_ORIENTATIONMODE == 0
                if( mCurrentRenderViewport[i].getCurrentTarget()->getOrientationMode() & 0x01 )
                {
                    std::swap( scissorRect[i].offset.x, scissorRect[i].offset.y );
                    std::swap( scissorRect[i].extent.width, scissorRect[i].extent.height );
                }
#endif
            }

            vkCmdSetScissor( mDevice->mGraphicsQueue.getCurrentCmdBuffer(), 0u, numViewports,
                             scissorRect );
        }

        mEntriesToFlush = 0;
        mVpChanged = false;
        mInterruptedRenderCommandEncoder = false;
    }
    //-------------------------------------------------------------------------
    inline void VulkanRenderSystem::endRenderPassDescriptor( bool isInterruptingRender )
    {
        if( mCurrentRenderPassDescriptor )
        {
            VulkanRenderPassDescriptor *passDesc =
                static_cast<VulkanRenderPassDescriptor *>( mCurrentRenderPassDescriptor );
            passDesc->performStoreActions( isInterruptingRender );

            mEntriesToFlush = 0;
            mVpChanged = true;

            mInterruptedRenderCommandEncoder = isInterruptingRender;

            if( !isInterruptingRender )
                RenderSystem::endRenderPassDescriptor();
            else
                mEntriesToFlush = RenderPassDescriptor::All;
        }
    }
    //-------------------------------------------------------------------------
    void VulkanRenderSystem::endRenderPassDescriptor() { endRenderPassDescriptor( false ); }
    //-------------------------------------------------------------------------
    TextureGpu *VulkanRenderSystem::createDepthBufferFor( TextureGpu *colourTexture,
                                                          bool preferDepthTexture,
                                                          PixelFormatGpu depthBufferFormat,
                                                          uint16 poolId,
                                                          uint8 numViews )
    {
        if( depthBufferFormat == PFG_UNKNOWN )
            depthBufferFormat = DepthBuffer::DefaultDepthBufferFormat;

        return RenderSystem::createDepthBufferFor( colourTexture, preferDepthTexture, depthBufferFormat,
                                                   poolId, numViews );
    }
    //-------------------------------------------------------------------------
    void VulkanRenderSystem::notifySwapchainCreated( VulkanWindow *window )
    {
        RenderPassDescriptorSet::const_iterator itor = mRenderPassDescs.begin();
        RenderPassDescriptorSet::const_iterator endt = mRenderPassDescs.end();

        while( itor != endt )
        {
            OGRE_ASSERT_HIGH( dynamic_cast<VulkanRenderPassDescriptor *>( *itor ) );
            VulkanRenderPassDescriptor *renderPassDesc =
                static_cast<VulkanRenderPassDescriptor *>( *itor );
            renderPassDesc->notifySwapchainCreated( window );
            ++itor;
        }
    }
    //-------------------------------------------------------------------------
    void VulkanRenderSystem::notifySwapchainDestroyed( VulkanWindow *window )
    {
        RenderPassDescriptorSet::const_iterator itor = mRenderPassDescs.begin();
        RenderPassDescriptorSet::const_iterator endt = mRenderPassDescs.end();

        while( itor != endt )
        {
            OGRE_ASSERT_HIGH( dynamic_cast<VulkanRenderPassDescriptor *>( *itor ) );
            VulkanRenderPassDescriptor *renderPassDesc =
                static_cast<VulkanRenderPassDescriptor *>( *itor );
            renderPassDesc->notifySwapchainDestroyed( window );
            ++itor;
        }
    }
    //-------------------------------------------------------------------------
    void VulkanRenderSystem::notifyRenderTextureNonResident( VulkanTextureGpu *texture )
    {
        RenderPassDescriptorSet::const_iterator itor = mRenderPassDescs.begin();
        RenderPassDescriptorSet::const_iterator endt = mRenderPassDescs.end();

        while( itor != endt )
        {
            OGRE_ASSERT_HIGH( dynamic_cast<VulkanRenderPassDescriptor *>( *itor ) );
            VulkanRenderPassDescriptor *renderPassDesc =
                static_cast<VulkanRenderPassDescriptor *>( *itor );
            renderPassDesc->notifyRenderTextureNonResident( texture );
            ++itor;
        }
    }
    //-------------------------------------------------------------------------
    VkRenderPass VulkanRenderSystem::getVkRenderPass( HlmsPassPso passPso, uint8 &outMrtCount )
    {
        uint8 mrtCount = 0;
        for( int i = 0; i < OGRE_MAX_MULTIPLE_RENDER_TARGETS; ++i )
        {
            if( passPso.colourFormat[i] != PFG_NULL )
                mrtCount = static_cast<uint8>( i ) + 1u;
        }
        outMrtCount = mrtCount;

        bool usesResolveAttachments = false;

        uint32 attachmentIdx = 0u;
        uint32 numColourAttachments = 0u;
        VkAttachmentDescription attachments[OGRE_MAX_MULTIPLE_RENDER_TARGETS * 2u + 2u];

        VkAttachmentReference colourAttachRefs[OGRE_MAX_MULTIPLE_RENDER_TARGETS];
        VkAttachmentReference resolveAttachRefs[OGRE_MAX_MULTIPLE_RENDER_TARGETS];
        VkAttachmentReference depthAttachRef;

        memset( attachments, 0, sizeof( attachments ) );
        memset( colourAttachRefs, 0, sizeof( colourAttachRefs ) );
        memset( resolveAttachRefs, 0, sizeof( resolveAttachRefs ) );
        memset( &depthAttachRef, 0, sizeof( depthAttachRef ) );

        for( size_t i = 0; i < mrtCount; ++i )
        {
            resolveAttachRefs[numColourAttachments].attachment = VK_ATTACHMENT_UNUSED;
            resolveAttachRefs[numColourAttachments].layout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;

            if( passPso.colourFormat[i] != PFG_NULL )
            {
                colourAttachRefs[numColourAttachments].attachment = attachmentIdx;
                colourAttachRefs[numColourAttachments].layout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;

                attachments[attachmentIdx].samples =
                    static_cast<VkSampleCountFlagBits>( passPso.sampleDescription.getColourSamples() );
                attachments[attachmentIdx].format = VulkanMappings::get( passPso.colourFormat[i] );
                attachments[attachmentIdx].initialLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
                attachments[attachmentIdx].finalLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
                ++attachmentIdx;

                if( passPso.resolveColourFormat[i] != PFG_NULL )
                {
                    usesResolveAttachments = true;

                    attachments[attachmentIdx].samples = VK_SAMPLE_COUNT_1_BIT;
                    attachments[attachmentIdx].format =
                        VulkanMappings::get( passPso.resolveColourFormat[i] );
                    attachments[attachmentIdx].initialLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
                    attachments[attachmentIdx].finalLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;

                    resolveAttachRefs[numColourAttachments].attachment = attachmentIdx;
                    resolveAttachRefs[numColourAttachments].layout =
                        VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
                    ++attachmentIdx;
                }
                ++numColourAttachments;
            }
        }

        if( passPso.depthFormat != PFG_NULL )
        {
            attachments[attachmentIdx].format = VulkanMappings::get( passPso.depthFormat );
            attachments[attachmentIdx].samples =
                static_cast<VkSampleCountFlagBits>( passPso.sampleDescription.getColourSamples() );
            attachments[attachmentIdx].initialLayout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL;
            attachments[attachmentIdx].finalLayout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL;

            depthAttachRef.attachment = attachmentIdx;
            depthAttachRef.layout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL;
            ++attachmentIdx;
        }

        VkSubpassDescription subpass;
        memset( &subpass, 0, sizeof( subpass ) );
        subpass.pipelineBindPoint = VK_PIPELINE_BIND_POINT_GRAPHICS;
        subpass.inputAttachmentCount = 0u;
        subpass.colorAttachmentCount = numColourAttachments;
        subpass.pColorAttachments = colourAttachRefs;
        subpass.pResolveAttachments = usesResolveAttachments ? resolveAttachRefs : 0;
        subpass.pDepthStencilAttachment = ( passPso.depthFormat != PFG_NULL ) ? &depthAttachRef : 0;

        VkRenderPassCreateInfo renderPassCreateInfo;
        makeVkStruct( renderPassCreateInfo, VK_STRUCTURE_TYPE_RENDER_PASS_CREATE_INFO );
        renderPassCreateInfo.attachmentCount = attachmentIdx;
        renderPassCreateInfo.pAttachments = attachments;
        renderPassCreateInfo.subpassCount = 1u;
        renderPassCreateInfo.pSubpasses = &subpass;

        // MULTIVIEW: the pipeline's render pass must carry the same view mask as the
        // pass it draws in (VulkanRenderPassDescriptor::setupFbo builds the same one).
        VkRenderPassMultiviewCreateInfo multiviewCi;
        uint32 viewMask = 0u;
        if( passPso.numViews > 1u )
        {
            viewMask = passPso.numViews >= 32u ? 0xFFFFFFFFu : ( ( 1u << passPso.numViews ) - 1u );
            makeVkStruct( multiviewCi, VK_STRUCTURE_TYPE_RENDER_PASS_MULTIVIEW_CREATE_INFO );
            multiviewCi.subpassCount = 1u;
            multiviewCi.pViewMasks = &viewMask;
            multiviewCi.correlationMaskCount = 1u;
            multiviewCi.pCorrelationMasks = &viewMask;
            renderPassCreateInfo.pNext = &multiviewCi;
        }

        VkRenderPass retVal = mCache->getRenderPass( renderPassCreateInfo );
        return retVal;
    }
    //-------------------------------------------------------------------------
    static VkPipelineStageFlags toVkPipelineStageFlags( ResourceLayout::Layout layout,
                                                        const bool bIsDepth )
    {
        switch( layout )
        {
        case ResourceLayout::PresentReady:
            return VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT;
        case ResourceLayout::RenderTarget:
        case ResourceLayout::RenderTargetReadOnly:
        case ResourceLayout::Clear:
            if( bIsDepth )
                return VK_PIPELINE_STAGE_EARLY_FRAGMENT_TESTS_BIT |
                       VK_PIPELINE_STAGE_LATE_FRAGMENT_TESTS_BIT;
            else
                return VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT;
        case ResourceLayout::Texture:
        case ResourceLayout::Uav:
            return VK_PIPELINE_STAGE_VERTEX_SHADER_BIT |
                   VK_PIPELINE_STAGE_TESSELLATION_CONTROL_SHADER_BIT |
                   VK_PIPELINE_STAGE_TESSELLATION_EVALUATION_SHADER_BIT |
                   VK_PIPELINE_STAGE_GEOMETRY_SHADER_BIT | VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT |
                   VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT;
        case ResourceLayout::MipmapGen:
            return VK_PIPELINE_STAGE_TRANSFER_BIT;
        case ResourceLayout::CopySrc:
        case ResourceLayout::CopyDst:
            return VK_PIPELINE_STAGE_TRANSFER_BIT;
        case ResourceLayout::ResolveDest:
            return VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT;
        case ResourceLayout::Undefined:
        case ResourceLayout::CopyEncoderManaged:
        case ResourceLayout::NumResourceLayouts:
            return 0;
        }

        return 0;
    }
    //-------------------------------------------------------------------------
    static VkPipelineStageFlags ogreToVkStageFlags( uint8 ogreStageMask )
    {
        VkPipelineStageFlags retVal = 0u;
        if( ogreStageMask & ( 1u << VertexShader ) )
            retVal |= VK_PIPELINE_STAGE_VERTEX_SHADER_BIT;
        if( ogreStageMask & ( 1u << PixelShader ) )
            retVal |= VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT;
        if( ogreStageMask & ( 1u << GeometryShader ) )
            retVal |= VK_PIPELINE_STAGE_GEOMETRY_SHADER_BIT;
        if( ogreStageMask & ( 1u << HullShader ) )
            retVal |= VK_PIPELINE_STAGE_TESSELLATION_CONTROL_SHADER_BIT;
        if( ogreStageMask & ( 1u << DomainShader ) )
            retVal |= VK_PIPELINE_STAGE_TESSELLATION_EVALUATION_SHADER_BIT;
        if( ogreStageMask & ( 1u << GPT_COMPUTE_PROGRAM ) )
            retVal |= VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT;

        return retVal;
    }
    //-------------------------------------------------------------------------
    void VulkanRenderSystem::endCopyEncoder()
    {
        mDevice->mGraphicsQueue.endCopyEncoder();
        // Jahshaka (ENGINE-UPGRADE-ASYNC-3): ...and the RECORDING queue's, where the routed copies are.
        if( mDevice->_jahRecordingOnCompute() )
            mDevice->_jahRecordQueue().endCopyEncoder();
    }
    //-------------------------------------------------------------------------
    void VulkanRenderSystem::executeResourceTransition( const ResourceTransitionArray &rstCollection )
    {
        if( rstCollection.empty() )
            return;

        // Needs to be done now, as it may change layouts of textures we're about to change
        mDevice->_jahRecordQueue().endAllEncoders();

        // Jahshaka (DETERMINISM-1): THE SOLVER KEEPS WHAT THE CALLER RESOLVED. Every caller resolves
        // its transitions BEFORE this call (the solver's records already moved to the new states),
        // and the endAllEncoders above can end a COPY encoder, whose end assumeTransition()s every
        // texture it copied back to its pre-copy layout with access Undefined - overwriting a newer
        // record with an older one. Measured: a depth-copy pass left the encoder open with the depth
        // as its source; the HZB build resolved the depth -> Texture (read, compute) and called here;
        // the encoder's end recorded it as a RenderTarget again while this barrier moved it to
        // SHADER_READ_ONLY - and the next depth pass, analysed against the stale record, began its
        // render pass with LOAD on an image in the wrong layout, unordered against the transition
        // (synchronization validation: READ_AFTER_WRITE, the load at EARLY_FRAGMENT_TESTS). The
        // barriers below put each texture exactly in its transition's new state, so that is the
        // state the solver keeps.
        {
            ResourceTransitionArray::const_iterator itor = rstCollection.begin();
            ResourceTransitionArray::const_iterator endt = rstCollection.end();
            while( itor != endt )
            {
                if( itor->resource && itor->resource->isTextureGpu() )
                {
                    mBarrierSolver.assumeTransition( static_cast<TextureGpu *>( itor->resource ),
                                                     itor->newLayout, itor->newAccess,
                                                     itor->newStageMask );
                }
                ++itor;
            }
        }

        VkPipelineStageFlags srcStage = 0u;
        VkPipelineStageFlags dstStage = 0u;

        VkMemoryBarrier memBarrier;

        uint32 bufferSrcBarrierBits = 0u;
        uint32 bufferDstBarrierBits = 0u;

        ResourceTransitionArray::const_iterator itor = rstCollection.begin();
        ResourceTransitionArray::const_iterator endt = rstCollection.end();

        while( itor != endt )
        {
            if( itor->resource && itor->resource->isTextureGpu() )
            {
                OGRE_ASSERT_MEDIUM( itor->oldLayout != ResourceLayout::CopyEncoderManaged &&
                                    "ResourceLayout::CopyEncoderManaged is never in oldLayout" );
                OGRE_ASSERT_MEDIUM( itor->newLayout != ResourceLayout::CopyEncoderManaged &&
                                    "ResourceLayout::CopyEncoderManaged is never in newLayout" );

                VulkanTextureGpu *texture = static_cast<VulkanTextureGpu *>( itor->resource );
                VkImageMemoryBarrier imageBarrier = texture->getImageMemoryBarrier();
                imageBarrier.oldLayout = VulkanMappings::get( itor->oldLayout, texture );
                imageBarrier.newLayout = VulkanMappings::get( itor->newLayout, texture );

                if( texture->isRenderWindowSpecific() &&
                    PixelFormatGpuUtils::isAccessible( texture->getPixelFormat() ) )
                {
                    // This is a swapchain (depth & stencil textures should not reach here).
                    //
                    // We must add the semaphore now. We may have to flush the queue earlier,
                    // before even reaching VulkanRenderPassDescriptor::performLoadActions.
                    OGRE_ASSERT_HIGH( dynamic_cast<VulkanTextureGpuWindow *>( texture ) );
                    VulkanTextureGpuWindow *textureVulkan =
                        static_cast<VulkanTextureGpuWindow *>( texture );
                    VkSemaphore semaphore = textureVulkan->getImageAcquiredSemaphore();
                    if( semaphore )
                    {
                        // We cannot start transition this texture commands until the semaphore says so.
                        mDevice->mGraphicsQueue.addWindowToWaitFor( semaphore );
                        srcStage |= VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT;
                    }
                }

                const bool bIsDepth = PixelFormatGpuUtils::isDepth( texture->getPixelFormat() );

                // If oldAccess == ResourceAccess::Undefined then this texture is used for
                // the first time on a new frame (but not necessarily the first time ever):
                // a kept content waits for every earlier command and memory write (Jahshaka,
                // below), a discardable one for nothing.
                //
                // dstStage needs to wait for srcStage to finish for the transition to happen though.
                if( itor->oldLayout != ResourceLayout::Texture &&
                    itor->oldLayout != ResourceLayout::Uav )
                {
                    srcStage |= toVkPipelineStageFlags( itor->oldLayout, bIsDepth );
                }

                if( itor->oldAccess != ResourceAccess::Undefined )
                {
                    if( itor->oldAccess & ResourceAccess::Write )
                    {
                        imageBarrier.srcAccessMask =
                            VulkanMappings::getAccessFlags( itor->oldLayout, itor->oldAccess, texture,
                                                            false ) &
                            c_srcValidAccessFlags;
                    }

                    if( itor->oldStageMask != 0u )
                        srcStage |= ogreToVkStageFlags( itor->oldStageMask );
                }
                else if( itor->oldLayout != ResourceLayout::Undefined &&
                         ( !texture->isDiscardableContent() ||
                           ( texture->isAsyncComputeShared() && mDevice->mAsyncCompute &&
                             mDevice->mAsyncCompute->hasComputeQueue() ) ) )
                {
                    // Jahshaka: A TEXTURE FIRST SEEN IN A FRAME WHOSE CONTENT IS KEPT WAITS FOR EVERYTHING
                    // BEFORE IT. The solver forgets every use at the frame's reset (RenderSystem::_update), so
                    // the first transition of a frame came here with no source stage and no source access --
                    // TOP, no dependency on any earlier work. The frame's boundary orders the previous frame's
                    // work (VulkanQueue::_jahOrderAfterEarlierWork), but not THIS frame's: measured, a scroll's
                    // one-frame commit (its slab voxelised earlier in the same frame, the store first seen at
                    // its in-place shift) loses cells with the boundary barrier alone and is exact with this
                    // source (gi.scroll_slab H; PHOTON-7 stage 2's read D2 closed it at its one site by an
                    // assumeTransition, stage 3's read F5 found three more sites of the class - the earlier
                    // work it races is not a solver-tracked use of the store). A texture whose content is KEPT
                    // is read for what earlier work wrote, so its source is every earlier command and every
                    // memory write; a DISCARDABLE texture (its old content never read) keeps the TOP source.
                    // Measured on gi.walk: no cost (a per-resource drain on first-seen BUFFERS cost the glass
                    // walk +3.0 ms a steady frame - the boundary barrier covers those). (ENGINE-UPGRADE-ASYNC's
                    // case, a texture the other queue touched, is the same rule: its last use is ordered only by
                    // the timeline wait, which the barrier must chain to - SYNC-HAZARD-WRITE-AFTER-WRITE measured
                    // with TOP.)
                    srcStage |= VK_PIPELINE_STAGE_ALL_COMMANDS_BIT;
                    imageBarrier.srcAccessMask |= VK_ACCESS_MEMORY_WRITE_BIT & c_srcValidAccessFlags;
                }

                // Jahshaka: AN ATTACHMENT LAYOUT WAS WRITTEN BY ITS RENDER PASS, WHATEVER THE
                // PASS'S OWN ACCESS SAID. A render pass writes its attachments at its end - the
                // store op and the final layout - even when the pass only READ them (a depth
                // tested but not written is tracked as ResourceAccess::Read) and even when the
                // solver has no record of the previous frame's use (oldAccess Undefined). A
                // layout transition is itself a write, so it must make that store available:
                // with srcAccessMask 0 it is a WRITE_AFTER_WRITE hazard (synchronization
                // validation: 174 hits on a depth re-shown in a second view, VIEWS-DEPTH-2;
                // the shadow maps of the Atom world, ATOM-BLACK-FRAMES-1). The stage is already
                // in srcStage (toVkPipelineStageFlags of the old layout, above).
                if( itor->oldLayout == ResourceLayout::RenderTarget ||
                    itor->oldLayout == ResourceLayout::RenderTargetReadOnly ||
                    itor->oldLayout == ResourceLayout::Clear )
                {
                    imageBarrier.srcAccessMask |= bIsDepth
                                                      ? VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT
                                                      : VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT;
                }

                imageBarrier.dstAccessMask =
                    VulkanMappings::getAccessFlags( itor->newLayout, itor->newAccess, texture, true );

                if( itor->newLayout != ResourceLayout::Texture &&
                    itor->newLayout != ResourceLayout::Uav )
                {
                    dstStage |= toVkPipelineStageFlags( itor->newLayout, bIsDepth );
                }

                if( itor->newStageMask != 0u )
                    dstStage |= ogreToVkStageFlags( itor->newStageMask );

                texture->mCurrLayout = imageBarrier.newLayout;

                mImageBarriers.push_back( imageBarrier );

                if( texture->isMultisample() && !texture->hasMsaaExplicitResolves() )
                {
                    // Rare case where we render to an implicit resolve without resolving
                    // (otherwise newLayout = ResolveDest), or more common case if we need
                    // to copy to/from an MSAA texture. We can also try to sample from texture.
                    // In all these cases keep MSAA texture in predictable layout.
                    //
                    // This cannot catch all use cases, but if you fall into something this
                    // doesn't catch, then you should probably be using explicit resolves
                    bool useNewLayoutForMsaa = itor->newLayout == ResourceLayout::RenderTarget ||
                                               itor->newLayout == ResourceLayout::ResolveDest ||
                                               itor->newLayout == ResourceLayout::CopySrc ||
                                               itor->newLayout == ResourceLayout::CopyDst;
                    bool useOldLayoutForMsaa = itor->oldLayout == ResourceLayout::RenderTarget ||
                                               itor->oldLayout == ResourceLayout::ResolveDest ||
                                               itor->oldLayout == ResourceLayout::CopySrc ||
                                               itor->oldLayout == ResourceLayout::CopyDst;
                    if( !useNewLayoutForMsaa )
                        imageBarrier.newLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
                    if( !useOldLayoutForMsaa )
                        imageBarrier.oldLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
                    imageBarrier.image = texture->getMsaaFramebufferName();
                    mImageBarriers.push_back( imageBarrier );
                }
            }
            else
            {
                srcStage |= ogreToVkStageFlags( itor->oldStageMask );
                dstStage |= ogreToVkStageFlags( itor->newStageMask );

                if( itor->oldAccess & ResourceAccess::Write )
                    bufferSrcBarrierBits |= VK_ACCESS_SHADER_WRITE_BIT;

                if( itor->newAccess & ResourceAccess::Read )
                    bufferDstBarrierBits |= VK_ACCESS_SHADER_READ_BIT;
                if( itor->newAccess & ResourceAccess::Write )
                    bufferDstBarrierBits |= VK_ACCESS_SHADER_WRITE_BIT;
            }
            ++itor;
        }

        uint32 numMemBarriers = 0u;
        if( bufferSrcBarrierBits || bufferDstBarrierBits )
        {
            makeVkStruct( memBarrier, VK_STRUCTURE_TYPE_MEMORY_BARRIER );
            memBarrier.srcAccessMask = bufferSrcBarrierBits & c_srcValidAccessFlags;
            memBarrier.dstAccessMask = bufferDstBarrierBits;
            numMemBarriers = 1u;
        }

        // Jahshaka (ENGINE-UPGRADE-ASYNC, the stage-2 read's W1): the masks fitted to the queue
        // that records -- inside an async bracket that is a compute-only family, which has no
        // attachment or fragment stages (a RenderTarget's COLOR_ATTACHMENT_OUTPUT, a pixel
        // reader's FRAGMENT_SHADER). The graphics queue: the device mask, as upstream.
        VulkanQueue &recordQueue = mDevice->_jahRecordQueue();
        recordQueue._jahFitBarrier( srcStage, dstStage, &memBarrier, numMemBarriers,
                                    mImageBarriers.begin(), static_cast<uint32>( mImageBarriers.size() ) );

        vkCmdPipelineBarrier( recordQueue.getCurrentCmdBuffer(), srcStage, dstStage,
                              0, numMemBarriers, &memBarrier, 0u, 0,
                              static_cast<uint32>( mImageBarriers.size() ), mImageBarriers.begin() );
        mImageBarriers.clear();
    }
    //-------------------------------------------------------------------------
    bool VulkanRenderSystem::_hlmsPipelineStateObjectCreated( HlmsPso *newPso, uint64 deadline )
    {
#if OGRE_DEBUG_MODE >= OGRE_DEBUG_MEDIUM
        debugLogPso( newPso );
#endif

        if( ( newPso->geometryShader && !mDevice->mDeviceFeatures.geometryShader ) ||
            ( newPso->tesselationHullShader && !mDevice->mDeviceFeatures.tessellationShader ) ||
            ( newPso->tesselationDomainShader && !mDevice->mDeviceFeatures.tessellationShader ) )
        {
            OGRE_EXCEPT( Exception::ERR_INVALIDPARAMS,
                         "Geometry or tesselation shaders are not supported",
                         "VulkanRenderSystem::_hlmsPipelineStateObjectCreated" );
        }

        size_t numShaderStages = 0u;
        VkPipelineShaderStageCreateInfo shaderStages[NumShaderTypes];

        VulkanRootLayout *rootLayout = 0;

        VulkanProgram *vertexShader = 0;
        VulkanProgram *pixelShader = 0;

        if( newPso->vertexShader )
        {
            vertexShader = static_cast<VulkanProgram *>( newPso->vertexShader->_getBindingDelegate() );
            vertexShader->fillPipelineShaderStageCi( shaderStages[numShaderStages++] );
            rootLayout = VulkanRootLayout::findBest( rootLayout, vertexShader->getRootLayout() );
        }

        if( newPso->geometryShader )
        {
            VulkanProgram *shader =
                static_cast<VulkanProgram *>( newPso->geometryShader->_getBindingDelegate() );
            shader->fillPipelineShaderStageCi( shaderStages[numShaderStages++] );
            rootLayout = VulkanRootLayout::findBest( rootLayout, shader->getRootLayout() );
        }

        if( newPso->tesselationHullShader )
        {
            VulkanProgram *shader =
                static_cast<VulkanProgram *>( newPso->tesselationHullShader->_getBindingDelegate() );
            shader->fillPipelineShaderStageCi( shaderStages[numShaderStages++] );
            rootLayout = VulkanRootLayout::findBest( rootLayout, shader->getRootLayout() );
        }

        if( newPso->tesselationDomainShader )
        {
            VulkanProgram *shader =
                static_cast<VulkanProgram *>( newPso->tesselationDomainShader->_getBindingDelegate() );
            shader->fillPipelineShaderStageCi( shaderStages[numShaderStages++] );
            rootLayout = VulkanRootLayout::findBest( rootLayout, shader->getRootLayout() );
        }

        if( newPso->pixelShader &&
            newPso->blendblock->mBlendChannelMask != HlmsBlendblock::BlendChannelForceDisabled )
        {
            pixelShader = static_cast<VulkanProgram *>( newPso->pixelShader->_getBindingDelegate() );
            pixelShader->fillPipelineShaderStageCi( shaderStages[numShaderStages++] );
            rootLayout = VulkanRootLayout::findBest( rootLayout, pixelShader->getRootLayout() );
        }

        if( !rootLayout )
        {
            String shaderNames =
                "The following shaders cannot be linked. Their Root Layouts are incompatible:\n";
            if( newPso->vertexShader )
            {
                shaderNames += newPso->vertexShader->getName() + "\n";
                static_cast<VulkanProgram *>( newPso->vertexShader->_getBindingDelegate() )
                    ->getRootLayout()
                    ->dump( shaderNames );
            }
            if( newPso->geometryShader )
            {
                shaderNames += newPso->geometryShader->getName() + "\n";
                static_cast<VulkanProgram *>( newPso->geometryShader->_getBindingDelegate() )
                    ->getRootLayout()
                    ->dump( shaderNames );
            }
            if( newPso->tesselationHullShader )
            {
                shaderNames += newPso->tesselationHullShader->getName() + "\n";
                static_cast<VulkanProgram *>( newPso->tesselationHullShader->_getBindingDelegate() )
                    ->getRootLayout()
                    ->dump( shaderNames );
            }
            if( newPso->tesselationDomainShader )
            {
                shaderNames += newPso->tesselationDomainShader->getName() + "\n";
                static_cast<VulkanProgram *>( newPso->tesselationDomainShader->_getBindingDelegate() )
                    ->getRootLayout()
                    ->dump( shaderNames );
            }
            if( newPso->pixelShader &&
                newPso->blendblock->mBlendChannelMask != HlmsBlendblock::BlendChannelForceDisabled )
            {
                shaderNames += newPso->pixelShader->getName() + "\n";
                static_cast<VulkanProgram *>( newPso->pixelShader->_getBindingDelegate() )
                    ->getRootLayout()
                    ->dump( shaderNames );
            }

            LogManager::getSingleton().logMessage( shaderNames, LML_CRITICAL );
            OGRE_EXCEPT( Exception::ERR_INVALIDPARAMS,
                         "Shaders cannot be linked together. Their Root Layouts are incompatible. See "
                         "Ogre.log for more info",
                         "VulkanRenderSystem::_hlmsPipelineStateObjectCreated" );
        }

        VkPipelineLayout layout = rootLayout->createVulkanHandles();

        VkPipelineVertexInputStateCreateInfo vertexFormatCi;
        makeVkStruct( vertexFormatCi, VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO );
        FastArray<VkVertexInputBindingDescription> bindingDescriptions;
        FastArray<VkVertexInputAttributeDescription> attributeDescriptions;

        if( newPso->vertexShader )
        {
            VulkanProgram *shader =
                static_cast<VulkanProgram *>( newPso->vertexShader->_getBindingDelegate() );

            shader->getLayoutForPso( newPso->vertexElements, bindingDescriptions,
                                     attributeDescriptions );

            vertexFormatCi.vertexBindingDescriptionCount =
                static_cast<uint32_t>( bindingDescriptions.size() );
            vertexFormatCi.vertexAttributeDescriptionCount =
                static_cast<uint32_t>( attributeDescriptions.size() );
            vertexFormatCi.pVertexBindingDescriptions = bindingDescriptions.begin();
            vertexFormatCi.pVertexAttributeDescriptions = attributeDescriptions.begin();
        }

        VkPipelineInputAssemblyStateCreateInfo inputAssemblyCi;
        makeVkStruct( inputAssemblyCi, VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO );
        inputAssemblyCi.topology = VulkanMappings::get( newPso->operationType );
        inputAssemblyCi.primitiveRestartEnable = newPso->enablePrimitiveRestart;

        VkPipelineTessellationStateCreateInfo tessStateCi;
        makeVkStruct( tessStateCi, VK_STRUCTURE_TYPE_PIPELINE_TESSELLATION_STATE_CREATE_INFO );
        tessStateCi.patchControlPoints = 1u;
        bool useTesselationState = mDevice->mDeviceFeatures.tessellationShader &&
                                   ( newPso->tesselationHullShader || newPso->tesselationDomainShader );

        VkPipelineViewportStateCreateInfo viewportStateCi;
        makeVkStruct( viewportStateCi, VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO );
        TODO_addVpCount_to_passpso;
        viewportStateCi.viewportCount = 1u;
        viewportStateCi.scissorCount = 1u;

        const float biasSign = mReverseDepth ? 1.0f : -1.0f;

        VkPipelineRasterizationStateCreateInfo rasterState;
        makeVkStruct( rasterState, VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO );
        rasterState.polygonMode = VulkanMappings::get( newPso->macroblock->mPolygonMode );
        rasterState.cullMode = VulkanMappings::get( newPso->macroblock->mCullMode );
        rasterState.frontFace = VK_FRONT_FACE_CLOCKWISE;
        rasterState.depthClampEnable = newPso->macroblock->mDepthClamp;
        rasterState.depthBiasEnable = newPso->macroblock->mDepthBiasConstant != 0.0f;
        rasterState.depthBiasConstantFactor = newPso->macroblock->mDepthBiasConstant * biasSign;
        rasterState.depthBiasClamp = 0.0f;
        rasterState.depthBiasSlopeFactor = newPso->macroblock->mDepthBiasSlopeScale * biasSign;
        rasterState.lineWidth = 1.0f;

        VkPipelineMultisampleStateCreateInfo mssCi;
        makeVkStruct( mssCi, VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO );
        mssCi.rasterizationSamples =
            static_cast<VkSampleCountFlagBits>( newPso->pass.sampleDescription.getColourSamples() );
        mssCi.alphaToCoverageEnable =
            newPso->blendblock->mAlphaToCoverage == HlmsBlendblock::A2cEnabled ||
            ( newPso->blendblock->mAlphaToCoverage == HlmsBlendblock::A2cEnabledMsaaOnly &&
              newPso->pass.sampleDescription.isMultisample() );

        VkPipelineDepthStencilStateCreateInfo depthStencilStateCi;
        makeVkStruct( depthStencilStateCi, VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO );
        depthStencilStateCi.depthTestEnable = newPso->macroblock->mDepthCheck;
        depthStencilStateCi.depthWriteEnable = newPso->macroblock->mDepthWrite;
        CompareFunction depthFunc = newPso->macroblock->mDepthFunc;
        if( mReverseDepth )
            depthFunc = reverseCompareFunction( depthFunc );
        depthStencilStateCi.depthCompareOp = VulkanMappings::get( depthFunc );
        depthStencilStateCi.stencilTestEnable = newPso->pass.stencilParams.enabled;
        if( newPso->pass.stencilParams.enabled )
        {
            depthStencilStateCi.front.failOp =
                VulkanMappings::get( newPso->pass.stencilParams.stencilFront.stencilFailOp );
            depthStencilStateCi.front.passOp =
                VulkanMappings::get( newPso->pass.stencilParams.stencilFront.stencilPassOp );
            depthStencilStateCi.front.depthFailOp =
                VulkanMappings::get( newPso->pass.stencilParams.stencilFront.stencilDepthFailOp );
            depthStencilStateCi.front.compareOp =
                VulkanMappings::get( newPso->pass.stencilParams.stencilFront.compareOp );
            depthStencilStateCi.front.compareMask = newPso->pass.stencilParams.readMask;
            depthStencilStateCi.front.writeMask = newPso->pass.stencilParams.writeMask;
            depthStencilStateCi.front.reference = 0;  // Dynamic state

            depthStencilStateCi.back.failOp =
                VulkanMappings::get( newPso->pass.stencilParams.stencilBack.stencilFailOp );
            depthStencilStateCi.back.passOp =
                VulkanMappings::get( newPso->pass.stencilParams.stencilBack.stencilPassOp );
            depthStencilStateCi.back.depthFailOp =
                VulkanMappings::get( newPso->pass.stencilParams.stencilBack.stencilDepthFailOp );
            depthStencilStateCi.back.compareOp =
                VulkanMappings::get( newPso->pass.stencilParams.stencilBack.compareOp );
            depthStencilStateCi.back.compareMask = newPso->pass.stencilParams.readMask;
            depthStencilStateCi.back.writeMask = newPso->pass.stencilParams.writeMask;
            depthStencilStateCi.back.reference = 0;  // Dynamic state
        }
        depthStencilStateCi.minDepthBounds = 0.0f;
        depthStencilStateCi.maxDepthBounds = 1.0f;

        VkPipelineColorBlendStateCreateInfo blendStateCi;
        makeVkStruct( blendStateCi, VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO );
        blendStateCi.logicOpEnable = false;
        uint8 mrtCount = 0;
        VkRenderPass renderPass = getVkRenderPass( newPso->pass, mrtCount );
        blendStateCi.attachmentCount = mrtCount;
        VkPipelineColorBlendAttachmentState blendStates[OGRE_MAX_MULTIPLE_RENDER_TARGETS];
        memset( blendStates, 0, sizeof( blendStates ) );

        if( newPso->blendblock->mSeparateBlend )
        {
            if( newPso->blendblock->mSourceBlendFactor == SBF_ONE &&
                newPso->blendblock->mDestBlendFactor == SBF_ZERO &&
                newPso->blendblock->mSourceBlendFactorAlpha == SBF_ONE &&
                newPso->blendblock->mDestBlendFactorAlpha == SBF_ZERO )
            {
                blendStates[0].blendEnable = false;
            }
            else
            {
                blendStates[0].blendEnable = true;
                blendStates[0].srcColorBlendFactor =
                    VulkanMappings::get( newPso->blendblock->mSourceBlendFactor );
                blendStates[0].dstColorBlendFactor =
                    VulkanMappings::get( newPso->blendblock->mDestBlendFactor );
                blendStates[0].colorBlendOp = VulkanMappings::get( newPso->blendblock->mBlendOperation );

                blendStates[0].srcAlphaBlendFactor =
                    VulkanMappings::get( newPso->blendblock->mSourceBlendFactorAlpha );
                blendStates[0].dstAlphaBlendFactor =
                    VulkanMappings::get( newPso->blendblock->mDestBlendFactorAlpha );
                blendStates[0].alphaBlendOp = blendStates[0].colorBlendOp;
            }
        }
        else
        {
            if( newPso->blendblock->mSourceBlendFactor == SBF_ONE &&
                newPso->blendblock->mDestBlendFactor == SBF_ZERO )
            {
                blendStates[0].blendEnable = false;
            }
            else
            {
                blendStates[0].blendEnable = true;
                blendStates[0].srcColorBlendFactor =
                    VulkanMappings::get( newPso->blendblock->mSourceBlendFactor );
                blendStates[0].dstColorBlendFactor =
                    VulkanMappings::get( newPso->blendblock->mDestBlendFactor );
                blendStates[0].colorBlendOp = VulkanMappings::get( newPso->blendblock->mBlendOperation );

                blendStates[0].srcAlphaBlendFactor = blendStates[0].srcColorBlendFactor;
                blendStates[0].dstAlphaBlendFactor = blendStates[0].dstColorBlendFactor;
                blendStates[0].alphaBlendOp = blendStates[0].colorBlendOp;
            }
        }
        blendStates[0].colorWriteMask =
            newPso->blendblock->mBlendChannelMask & HlmsBlendblock::BlendChannelAll;

        for( int i = 1; i < mrtCount; ++i )
            blendStates[i] = blendStates[0];

        blendStateCi.pAttachments = blendStates;

        // Having viewport hardcoded into PSO is crazy.
        // It could skyrocket the number of required PSOs and heavily neutralize caches.
        const VkDynamicState dynamicStates[] = { VK_DYNAMIC_STATE_VIEWPORT, VK_DYNAMIC_STATE_SCISSOR,
                                                 VK_DYNAMIC_STATE_STENCIL_REFERENCE };

        VkPipelineDynamicStateCreateInfo dynamicStateCi;
        makeVkStruct( dynamicStateCi, VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO );
        dynamicStateCi.dynamicStateCount = sizeof( dynamicStates ) / sizeof( dynamicStates[0] );
        dynamicStateCi.pDynamicStates = dynamicStates;

        VkGraphicsPipelineCreateInfo pipeline;
        makeVkStruct( pipeline, VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO );

        bool deadlineMissed =
            deadline != UINT64_MAX &&
            (int64)( Root::getSingleton().getTimer()->getMilliseconds() - deadline ) > 0;
        pipeline.flags = deadlineMissed && mDevice->mDeviceExtraFeatures.pipelineCreationCacheControl
                             ? VK_PIPELINE_CREATE_FAIL_ON_PIPELINE_COMPILE_REQUIRED_BIT_EXT
                             : 0;
        pipeline.layout = layout;
        pipeline.stageCount = static_cast<uint32>( numShaderStages );
        pipeline.pStages = shaderStages;
        pipeline.pVertexInputState = &vertexFormatCi;
        pipeline.pInputAssemblyState = &inputAssemblyCi;
        pipeline.pTessellationState = useTesselationState ? &tessStateCi : nullptr;
        pipeline.pViewportState = &viewportStateCi;
        pipeline.pRasterizationState = &rasterState;
        pipeline.pMultisampleState = &mssCi;
        pipeline.pDepthStencilState = &depthStencilStateCi;
        pipeline.pColorBlendState = &blendStateCi;
        pipeline.pDynamicState = &dynamicStateCi;
        pipeline.renderPass = renderPass;

#if OGRE_DEBUG_MODE >= OGRE_DEBUG_HIGH
        mValidationError = false;
#endif

        VkPipeline vulkanPso = 0;
        const bool jahCreates = !( deadlineMissed && !mDevice->mDeviceExtraFeatures.pipelineCreationCacheControl );
        // (Jahshaka, SHADER-SYSTEM-1 stage 8) the compile report's entry: the driver's own account of the create
        VulkanDevice::JahFeedback jahFb;
        mDevice->jahFeedbackBegin( jahFb, pipeline.pNext );
        const std::chrono::steady_clock::time_point jahT0 = std::chrono::steady_clock::now();
        VkResult result = !jahCreates ? VK_PIPELINE_COMPILE_REQUIRED_EXT
                                      : vkCreateGraphicsPipelines( mDevice->mDevice, mDevice->mPipelineCache, 1u,
                                                                   &pipeline, 0, &vulkanPso );
        // (Jahshaka) the driver's time (RenderSystem::getJahCompileCosts), when it was asked
        if( jahCreates )
        {
            _jahNoteGraphicsPso( static_cast<uint64>( std::chrono::duration_cast<std::chrono::microseconds>(
                                                          std::chrono::steady_clock::now() - jahT0 )
                                                          .count() ) );
        }
        {
            const auto jahKey = []( const GpuProgramPtr &p ) -> uint64 {
                const GpuProgram *g = p ? p->_getBindingDelegate() : 0;
                return g ? static_cast<uint64>( std::hash<String>()( g->_jahMicrocodeCacheKey() ) ) : 0u;
            };
            // A deadline past with no create asked is DEFERRED like the driver's COMPILE_REQUIRED: never a miss
            VulkanDevice::jahFeedbackNote( jahFb, JahKindGraphics, newPso->pixelShader
                                                                       ? newPso->pixelShader->getName().c_str()
                                                                       : "",
                                           VulkanDevice::jahResultOf( result ), jahKey( newPso->vertexShader ),
                                           jahKey( newPso->pixelShader ) );
        }
        if( result == VK_PIPELINE_COMPILE_REQUIRED_EXT )
            return false;

        checkVkResult( mDevice, result, "vkCreateGraphicsPipelines" );

#if OGRE_DEBUG_MODE >= OGRE_DEBUG_MEDIUM
        if( mValidationError )
        {
            LogManager::getSingleton().logMessage( "Validation error:" );

            // This isn't legal C++ but it's a debug function not intended for production
            GpuProgramPtr *shaders = &newPso->vertexShader;
            for( size_t i = 0u; i < NumShaderTypes; ++i )
            {
                if( !shaders[i] )
                    continue;

                VulkanProgram *shader =
                    static_cast<VulkanProgram *>( shaders[i]->_getBindingDelegate() );

                String debugDump;
                shader->debugDump( debugDump );
                LogManager::getSingleton().logMessage( debugDump );
            }
        }
#endif

        VulkanHlmsPso *pso = new VulkanHlmsPso( vulkanPso, rootLayout );
        newPso->rsData = pso;
        return true;
    }
    //-------------------------------------------------------------------------
    void VulkanRenderSystem::_hlmsPipelineStateObjectDestroyed( HlmsPso *pso )
    {
        if( pso == mPso )
        {
            mUavRenderingDirty = true;
            mGlobalTable.setAllDirty();
            mTableDirty = true;
            mPso = 0;
        }

        // graphics pipeline creation could have been skipped
        if( VulkanHlmsPso *vulkanPso = static_cast<VulkanHlmsPso *>( pso->rsData ) )
        {
            pso->rsData = 0;
            delayed_vkDestroyPipeline( mVaoManager, mDevice->mDevice, vulkanPso->pso, 0 );
            delete vulkanPso;
        }
    }

    void VulkanRenderSystem::_hlmsMacroblockCreated( HlmsMacroblock *newBlock )
    {
        Log *defaultLog = LogManager::getSingleton().getDefaultLog();
        if( defaultLog )
        {
            defaultLog->logMessage( String( " _hlmsMacroblockCreated " ) );
        }
    }

    void VulkanRenderSystem::_hlmsMacroblockDestroyed( HlmsMacroblock *block ) {}

    void VulkanRenderSystem::_hlmsBlendblockCreated( HlmsBlendblock *newBlock )
    {
        Log *defaultLog = LogManager::getSingleton().getDefaultLog();
        if( defaultLog )
        {
            defaultLog->logMessage( String( " _hlmsBlendblockCreated " ) );
        }
    }

    void VulkanRenderSystem::_hlmsBlendblockDestroyed( HlmsBlendblock *block ) {}

    void VulkanRenderSystem::_hlmsSamplerblockCreated( HlmsSamplerblock *newBlock )
    {
        Log *defaultLog = LogManager::getSingleton().getDefaultLog();
        if( defaultLog )
        {
            defaultLog->logMessage( String( " _hlmsSamplerblockCreated " ) );
        }

        VkSamplerCreateInfo samplerDescriptor;
        makeVkStruct( samplerDescriptor, VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO );
        samplerDescriptor.minFilter = VulkanMappings::get( newBlock->mMinFilter );
        samplerDescriptor.magFilter = VulkanMappings::get( newBlock->mMagFilter );
        samplerDescriptor.mipmapMode = VulkanMappings::getMipFilter( newBlock->mMipFilter );
        samplerDescriptor.mipLodBias = newBlock->mMipLodBias;
        float maxAllowedAnisotropy = mDevice->mDeviceProperties.limits.maxSamplerAnisotropy;
        samplerDescriptor.maxAnisotropy = newBlock->mMaxAnisotropy > maxAllowedAnisotropy
                                              ? maxAllowedAnisotropy
                                              : newBlock->mMaxAnisotropy;
        samplerDescriptor.anisotropyEnable =
            ( mDevice->mDeviceFeatures.samplerAnisotropy == VK_TRUE ) &&
            ( samplerDescriptor.maxAnisotropy > 1.0f ? VK_TRUE : VK_FALSE );
        samplerDescriptor.addressModeU = VulkanMappings::get( newBlock->mU );
        samplerDescriptor.addressModeV = VulkanMappings::get( newBlock->mV );
        samplerDescriptor.addressModeW = VulkanMappings::get( newBlock->mW );
        samplerDescriptor.unnormalizedCoordinates = VK_FALSE;
        samplerDescriptor.minLod = newBlock->mMinLod;
        samplerDescriptor.maxLod = newBlock->mMaxLod;

        if( newBlock->mCompareFunction != NUM_COMPARE_FUNCTIONS )
        {
            samplerDescriptor.compareEnable = VK_TRUE;
            samplerDescriptor.compareOp = VulkanMappings::get( newBlock->mCompareFunction );
        }

        VkSampler textureSampler;
        VkResult result = vkCreateSampler( mDevice->mDevice, &samplerDescriptor, 0, &textureSampler );
        checkVkResult( mDevice, result, "vkCreateSampler" );

#if OGRE_ARCH_TYPE == OGRE_ARCHITECTURE_64
        newBlock->mRsData = textureSampler;
#else  // VK handles are always 64bit, even on 32bit systems
        newBlock->mRsData = new uint64( textureSampler );
#endif
    }
    //-------------------------------------------------------------------------
    void VulkanRenderSystem::_hlmsSamplerblockDestroyed( HlmsSamplerblock *block )
    {
        assert( block->mRsData );
#if OGRE_ARCH_TYPE == OGRE_ARCHITECTURE_64
        VkSampler textureSampler = static_cast<VkSampler>( block->mRsData );
#else  // VK handles are always 64bit, even on 32bit systems
        VkSampler textureSampler = *static_cast<VkSampler *>( block->mRsData );
        delete(uint64 *)block->mRsData;
#endif
        delayed_vkDestroySampler( mVaoManager, mDevice->mDevice, textureSampler, 0 );
    }
    //-------------------------------------------------------------------------
    void VulkanRenderSystem::_descriptorSetTextureCreated( DescriptorSetTexture *newSet )
    {
        VulkanDescriptorSetTexture *vulkanSet = new VulkanDescriptorSetTexture( *newSet );
        newSet->mRsData = vulkanSet;
    }
    //-------------------------------------------------------------------------
    void VulkanRenderSystem::_descriptorSetTextureDestroyed( DescriptorSetTexture *set )
    {
        OGRE_ASSERT_LOW( set->mRsData );
        VulkanDescriptorSetTexture *vulkanSet =
            static_cast<VulkanDescriptorSetTexture *>( set->mRsData );
        if( mGlobalTable.bakedDescriptorSets[BakedDescriptorSets::Textures] ==
            &vulkanSet->mWriteDescSet )
        {
            mGlobalTable.bakedDescriptorSets[BakedDescriptorSets::Textures] = 0;
            mGlobalTable.dirtyBakedTextures = true;
            mTableDirty = true;
        }
        if( mComputeTable.bakedDescriptorSets[BakedDescriptorSets::Textures] ==
            &vulkanSet->mWriteDescSet )
        {
            mComputeTable.bakedDescriptorSets[BakedDescriptorSets::Textures] = 0;
            mComputeTable.dirtyBakedTextures = true;
            mComputeTableDirty = true;
        }
        delete vulkanSet;
        set->mRsData = 0;
    }
    //-------------------------------------------------------------------------
    void VulkanRenderSystem::_descriptorSetTexture2Created( DescriptorSetTexture2 *newSet )
    {
        VulkanDescriptorSetTexture2 *vulkanSet = new VulkanDescriptorSetTexture2( *newSet );
        newSet->mRsData = vulkanSet;
    }
    //-------------------------------------------------------------------------
    void VulkanRenderSystem::_descriptorSetTexture2Destroyed( DescriptorSetTexture2 *set )
    {
        OGRE_ASSERT_LOW( set->mRsData );
        VulkanDescriptorSetTexture2 *vulkanSet =
            static_cast<VulkanDescriptorSetTexture2 *>( set->mRsData );
        if( mGlobalTable.bakedDescriptorSets[BakedDescriptorSets::ReadOnlyBuffers] ==
            &vulkanSet->mWriteDescSets[0] )
        {
            mGlobalTable.bakedDescriptorSets[BakedDescriptorSets::ReadOnlyBuffers] = 0;
            mGlobalTable.bakedDescriptorSets[BakedDescriptorSets::TexBuffers] = 0;
            mGlobalTable.bakedDescriptorSets[BakedDescriptorSets::Textures] = 0;
            mGlobalTable.dirtyBakedTextures = true;
            mTableDirty = true;
        }
        if( mComputeTable.bakedDescriptorSets[BakedDescriptorSets::ReadOnlyBuffers] ==
            &vulkanSet->mWriteDescSets[0] )
        {
            mComputeTable.bakedDescriptorSets[BakedDescriptorSets::ReadOnlyBuffers] = 0;
            mComputeTable.bakedDescriptorSets[BakedDescriptorSets::TexBuffers] = 0;
            mComputeTable.bakedDescriptorSets[BakedDescriptorSets::Textures] = 0;
            mComputeTable.dirtyBakedTextures = true;
            mComputeTableDirty = true;
        }
        vulkanSet->destroy( mVaoManager, mDevice->mDevice, *set );
        delete vulkanSet;
        set->mRsData = 0;
    }
    //-------------------------------------------------------------------------
    void VulkanRenderSystem::_descriptorSetSamplerCreated( DescriptorSetSampler *newSet )
    {
        VulkanDescriptorSetSampler *vulkanSet = new VulkanDescriptorSetSampler( *newSet, mDummySampler );
        newSet->mRsData = vulkanSet;
    }
    //-------------------------------------------------------------------------
    void VulkanRenderSystem::_descriptorSetSamplerDestroyed( DescriptorSetSampler *set )
    {
        OGRE_ASSERT_LOW( set->mRsData );
        VulkanDescriptorSetSampler *vulkanSet =
            static_cast<VulkanDescriptorSetSampler *>( set->mRsData );
        if( mGlobalTable.bakedDescriptorSets[BakedDescriptorSets::Samplers] ==
            &vulkanSet->mWriteDescSet )
        {
            // JAHSHAKA fork 1bccc3f93+a98e2b0af (was 0041). Was `= &vulkanSet->mWriteDescSet`, i.e. the address of the
            // object being destroyed on the very next line -- a dangling pointer that the
            // comparison in _setSamplers then matches against a recycled allocation, skipping the
            // rebind. The compute twin eight lines below has always cleared it correctly; this is
            // the same bug class as the descriptor-cache ABA this patch's other hunks fix.
            mGlobalTable.bakedDescriptorSets[BakedDescriptorSets::Samplers] = 0;
            mGlobalTable.dirtyBakedSamplers = true;
            mTableDirty = true;
        }
        if( mComputeTable.bakedDescriptorSets[BakedDescriptorSets::Samplers] ==
            &vulkanSet->mWriteDescSet )
        {
            mComputeTable.bakedDescriptorSets[BakedDescriptorSets::Samplers] = 0;
            mComputeTable.dirtyBakedSamplers = true;
            mComputeTableDirty = true;
        }
        delete vulkanSet;
        set->mRsData = 0;
    }
    //-------------------------------------------------------------------------
    void VulkanRenderSystem::_descriptorSetUavCreated( DescriptorSetUav *newSet )
    {
        VulkanDescriptorSetUav *vulkanSet = new VulkanDescriptorSetUav( *newSet );
        newSet->mRsData = vulkanSet;
    }
    //-------------------------------------------------------------------------
    void VulkanRenderSystem::_descriptorSetUavDestroyed( DescriptorSetUav *set )
    {
        OGRE_ASSERT_LOW( set->mRsData );

        VulkanDescriptorSetUav *vulkanSet = reinterpret_cast<VulkanDescriptorSetUav *>( set->mRsData );
        if( mGlobalTable.bakedDescriptorSets[BakedDescriptorSets::UavBuffers] ==
            &vulkanSet->mWriteDescSets[0] )
        {
            mGlobalTable.bakedDescriptorSets[BakedDescriptorSets::UavBuffers] = 0;
            mGlobalTable.bakedDescriptorSets[BakedDescriptorSets::UavTextures] = 0;
            mGlobalTable.dirtyBakedUavs = true;
            mTableDirty = true;
        }
        if( mComputeTable.bakedDescriptorSets[BakedDescriptorSets::UavBuffers] ==
            &vulkanSet->mWriteDescSets[0] )
        {
            mComputeTable.bakedDescriptorSets[BakedDescriptorSets::UavBuffers] = 0;
            mComputeTable.bakedDescriptorSets[BakedDescriptorSets::UavTextures] = 0;
            mComputeTable.dirtyBakedUavs = true;
            mComputeTableDirty = true;
        }
        if( mUavRenderingDescSet && mUavRenderingDescSet->mRsData == set->mRsData )
        {
            mUavRenderingDescSet = 0;
            mUavRenderingDirty = true;
        }
        vulkanSet->destroy( *set );
        delete vulkanSet;

        set->mRsData = 0;
    }
    //-------------------------------------------------------------------------
    void VulkanRenderSystem::setStencilBufferParams( uint32 refValue,
                                                     const StencilParams &stencilParams )
    {
        mDevice->_jahRequireGraphics( "a stencil reference (vkCmdSetStencilReference)" );   // Jahshaka (ENGINE-UPGRADE-ASYNC stage 2)
        RenderSystem::setStencilBufferParams( refValue, stencilParams );

        // There are two main cases:
        // 1. The active render encoder is valid and will be subsequently used for drawing.
        //      We need to set the stencil reference value on this encoder. We do this below.
        // 2. The active render is invalid or is about to go away.
        //      In this case, we need to set the stencil reference value on the new encoder when it
        //      is created (In this case, the setStencilReferenceValue below in this wasted, but it
        //      is inexpensive).

        // Save this info so we can transfer it into a new encoder if necessary
        mStencilEnabled = stencilParams.enabled;
        if( mStencilEnabled )
        {
            mStencilRefValue = refValue;

            if( mDevice->mGraphicsQueue.getEncoderState() == VulkanQueue::EncoderGraphicsOpen )
            {
                vkCmdSetStencilReference( mDevice->mGraphicsQueue.getCurrentCmdBuffer(),
                                          VK_STENCIL_FACE_FRONT_AND_BACK, mStencilRefValue );
            }
        }
    }
    //-------------------------------------------------------------------------
    inline bool isPowerOf2( uint32 x ) { return ( x & ( x - 1u ) ) == 0u; }
    SampleDescription VulkanRenderSystem::validateSampleDescription( const SampleDescription &sampleDesc,
                                                                     PixelFormatGpu format,
                                                                     uint32 textureFlags )
    {
        if( !mDevice )
        {
            // TODO
            return sampleDesc;
        }

        // TODO: Spec says framebufferColorSampleCounts & co. contains the base minimum for all formats
        // and we can use vkGetPhysicalDeviceImageFormatProperties to check for MSAA settings that may go
        // BEYOND that mask for a specific format (honestly I don't trust Android drivers to implement
        // vkGetPhysicalDeviceImageFormatProperties properly).
        const VkPhysicalDeviceLimits &deviceLimits = mDevice->mDeviceProperties.limits;

        if( sampleDesc.getCoverageSamples() != 0u )
        {
            // EQAA / CSAA.
            // TODO: Support VK_AMD_mixed_attachment_samples & VK_NV_framebuffer_mixed_samples.
            return validateSampleDescription(
                SampleDescription( sampleDesc.getMaxSamples(), sampleDesc.getMsaaPattern() ), format,
                textureFlags );
        }
        else
        {
            // MSAA.
            VkSampleCountFlags supportedSampleCounts = ( VK_SAMPLE_COUNT_64_BIT << 1 ) - 1;

            if( format == PFG_NULL )
            {
                // PFG_NULL is always NotTexture and can't be Uav,
                // let's just return to the user what they intended to ask.
                supportedSampleCounts = deviceLimits.framebufferNoAttachmentsSampleCounts;
            }
            else if( textureFlags & TextureFlags::Uav )
            {
                supportedSampleCounts &= deviceLimits.storageImageSampleCounts;
            }
            else
            {
                const bool isDepth = PixelFormatGpuUtils::isDepth( format );
                const bool isStencil = PixelFormatGpuUtils::isStencil( format );
                const bool isInteger = PixelFormatGpuUtils::isInteger( format );

                if( textureFlags & ( TextureFlags::NotTexture | TextureFlags::RenderToTexture |
                                     TextureFlags::RenderWindowSpecific ) )
                {
                    // frame buffer
                    if( !isDepth && !isStencil && !isInteger )
                        supportedSampleCounts &= deviceLimits.framebufferColorSampleCounts;
                    if( isDepth || ( textureFlags & TextureFlags::RenderWindowSpecific ) )
                        supportedSampleCounts &= deviceLimits.framebufferDepthSampleCounts;
                    if( isStencil || ( textureFlags & TextureFlags::RenderWindowSpecific ) )
                        supportedSampleCounts &= deviceLimits.framebufferStencilSampleCounts;
                    if( isInteger )
                    {
                        // TODO: Query Vulkan 1.2 / extensions to get
                        // framebufferIntegerColorSampleCounts.
                        supportedSampleCounts &= VK_SAMPLE_COUNT_1_BIT;
                    }
                }

                if( 0 == ( textureFlags & TextureFlags::NotTexture ) )
                {
                    // sampled image
                    if( !isDepth && !isStencil && !isInteger )
                        supportedSampleCounts &= deviceLimits.sampledImageColorSampleCounts;
                    if( isDepth || ( textureFlags & TextureFlags::RenderWindowSpecific ) )
                        supportedSampleCounts &= deviceLimits.sampledImageDepthSampleCounts;
                    if( isStencil || ( textureFlags & TextureFlags::RenderWindowSpecific ) )
                        supportedSampleCounts &= deviceLimits.sampledImageStencilSampleCounts;
                    if( isInteger )
                        supportedSampleCounts &= deviceLimits.sampledImageIntegerSampleCounts;
                }
            }

            uint8 samples = sampleDesc.getColourSamples();
            OGRE_ASSERT_LOW( isPowerOf2( samples ) );
            while( samples > 0u )
            {
                if( supportedSampleCounts & samples )
                    return SampleDescription( samples, sampleDesc.getMsaaPattern() );
                samples = samples >> 1u;
            }

            // Ouch. The format is not supported. Return "something".
            return SampleDescription( 0u, sampleDesc.getMsaaPattern() );
        }
    }
    //-------------------------------------------------------------------------
    bool VulkanRenderSystem::isSameLayout( ResourceLayout::Layout a, ResourceLayout::Layout b,
                                           const TextureGpu *texture, bool bIsDebugCheck ) const
    {
        return VulkanMappings::get( a, texture ) == VulkanMappings::get( b, texture );
    }
}  // namespace Ogre
