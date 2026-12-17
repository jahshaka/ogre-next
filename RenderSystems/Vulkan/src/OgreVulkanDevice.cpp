/*
-----------------------------------------------------------------------------
This source file is part of OGRE-Next
    (Object-oriented Graphics Rendering Engine)
For the latest info, see http://www.ogre3d.org/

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

#include "OgreVulkanDevice.h"

#include "OgreVulkanAsyncComputeQueue.h"

#include "OgreVulkanRenderSystem.h"
#include "OgreVulkanWindow.h"
#include "Vao/OgreVulkanVaoManager.h"

#include "OgreException.h"
#include "OgreStringConverter.h"

#include "OgreVulkanUtils.h"

#include "vulkan/vulkan_core.h"

#include <stdlib.h>

#ifdef OGRE_VULKAN_USE_SWAPPY
#    include "swappy/swappyVk.h"
#endif

#if OGRE_ARCH_TYPE == OGRE_ARCHITECTURE_32
#    define OGRE_HASH128_FUNC MurmurHash3_x86_128
#else
#    define OGRE_HASH128_FUNC MurmurHash3_x64_128
#endif

#define OGRE_VK_KHR_WIN32_SURFACE_EXTENSION_NAME "VK_KHR_win32_surface"
#define OGRE_VK_KHR_XCB_SURFACE_EXTENSION_NAME "VK_KHR_xcb_surface"
#define OGRE_VK_KHR_ANDROID_SURFACE_EXTENSION_NAME "VK_KHR_android_surface"
#define OGRE_VK_EXT_METAL_SURFACE_EXTENSION_NAME "VK_EXT_metal_surface"

#define TODO_findRealPresentQueue

namespace Ogre
{
    bool VulkanDevice::msDiagnosticCheckpointsAllowed = false;  // see the declaration
    bool VulkanDevice::msDeviceFaultAllowed = false;            // see the declaration
    PFN_vkDebugUtilsMessengerCallbackEXT VulkanInstance::msJahAddressBindingCallback = nullptr;  // see the declaration
    void *VulkanInstance::msJahAddressBindingUserData = nullptr;

    FastArray<const char *> VulkanInstance::enabledExtensions;  // sorted
    FastArray<const char *> VulkanInstance::enabledLayers;      // sorted
#if OGRE_DEBUG_MODE >= OGRE_DEBUG_HIGH
    bool VulkanInstance::hasValidationLayers = false;
#endif

    bool StrCmpLess( const char *a, const char *b ) { return strcmp( a, b ) < 0; }

    void sortAndRelocate( FastArray<const char *> &ar, String &hostStr )
    {
        std::sort( ar.begin(), ar.end(), StrCmpLess );

        size_t sz = 0;
        for( auto p : ar )
            sz += strlen( p ) + 1;

        hostStr.resize( 0 );
        hostStr.reserve( sz );

        for( auto &p : ar )
        {
            sz = hostStr.size();
            hostStr.append( p, strlen( p ) + 1 );  // embedded '\0'
            p = &hostStr[sz];
        }
    };

    //-------------------------------------------------------------------------
    void VulkanInstance::enumerateExtensionsAndLayers( VulkanExternalInstance *externalInstance )
    {
        LogManager::getSingleton().logMessage( externalInstance == nullptr
                                                   ? "Vulkan: Initializing"
                                                   : "Vulkan: Initializing with external VkInstance" );

        // Jahshaka local patch (upstream-reportable): these are static and were never
        // cleared, so a second RenderSystem in the same process (Root destroyed and
        // re-created) accumulated the previous run's entries. Their pointers referenced
        // the host string that sortAndRelocate() resets, so the names were garbage and
        // vkCreateInstance failed with VK_ERROR_EXTENSION_NOT_PRESENT.
        enabledExtensions.clear();
        enabledLayers.clear();

        // Enumerate supported extensions
        FastArray<VkExtensionProperties> availableExtensions;
        uint32 numExtensions = 0u;
        VkResult result = vkEnumerateInstanceExtensionProperties( 0, &numExtensions, 0 );
        checkVkResult( nullptr, result, "vkEnumerateInstanceExtensionProperties" );

        availableExtensions.resize( numExtensions );
        result =
            vkEnumerateInstanceExtensionProperties( 0, &numExtensions, availableExtensions.begin() );
        checkVkResult( nullptr, result, "vkEnumerateInstanceExtensionProperties" );

        for( const VkExtensionProperties &ext : availableExtensions )
        {
            LogManager::getSingleton().logMessage( "Vulkan: Found instance extension: " +
                                                   String( ext.extensionName ) );
        }

        // Enumerate supported layers
        FastArray<VkLayerProperties> availableLayers;
        uint32 numInstanceLayers = 0u;
        result = vkEnumerateInstanceLayerProperties( &numInstanceLayers, 0 );
        checkVkResult( nullptr, result, "vkEnumerateInstanceLayerProperties" );

        availableLayers.resize( numInstanceLayers );
        result = vkEnumerateInstanceLayerProperties( &numInstanceLayers, availableLayers.begin() );
        checkVkResult( nullptr, result, "vkEnumerateInstanceLayerProperties" );

        for( auto &layer : availableLayers )
            LogManager::getSingleton().logMessage( "Vulkan: Found instance layer: " +
                                                   String( layer.layerName ) );

        if( !externalInstance )
        {
            // Enable supported extensions we may want
            enabledExtensions.push_back( VK_KHR_SURFACE_EXTENSION_NAME );
            for( auto &ext : availableExtensions )
            {
                const String extensionName = ext.extensionName;
#ifdef OGRE_VULKAN_WINDOW_WIN32
                if( extensionName == OGRE_VK_KHR_WIN32_SURFACE_EXTENSION_NAME )
                    enabledExtensions.push_back( OGRE_VK_KHR_WIN32_SURFACE_EXTENSION_NAME );
#endif
#ifdef OGRE_VULKAN_WINDOW_XCB
                if( extensionName == OGRE_VK_KHR_XCB_SURFACE_EXTENSION_NAME )
                    enabledExtensions.push_back( OGRE_VK_KHR_XCB_SURFACE_EXTENSION_NAME );
#endif
#ifdef OGRE_VULKAN_WINDOW_ANDROID
                if( extensionName == OGRE_VK_KHR_ANDROID_SURFACE_EXTENSION_NAME )
                    enabledExtensions.push_back( OGRE_VK_KHR_ANDROID_SURFACE_EXTENSION_NAME );
#endif
#ifdef OGRE_VULKAN_WINDOW_METAL
                // MoltenVK's surface extension (VulkanMetalWindow). Availability-gated
                // like every other platform surface: the support object is only marked
                // usable when this made it into the enabled list.
                if( extensionName == OGRE_VK_EXT_METAL_SURFACE_EXTENSION_NAME )
                    enabledExtensions.push_back( OGRE_VK_EXT_METAL_SURFACE_EXTENSION_NAME );
#endif
#if OGRE_DEBUG_MODE >= OGRE_DEBUG_HIGH
                if( extensionName == VK_EXT_DEBUG_REPORT_EXTENSION_NAME )
                    enabledExtensions.push_back( VK_EXT_DEBUG_REPORT_EXTENSION_NAME );
#endif
                // Jahshaka (ENGINE-UPGRADE-ASYNC stage 0): the command-buffer labels are a
                // RUNTIME switch too (jahPassLabelsRequested), so a capture of a release
                // install (OGRE_DEBUG_MODE 0) can name its passes.
#if OGRE_DEBUG_MODE >= OGRE_DEBUG_MEDIUM
                if( extensionName == VK_EXT_DEBUG_UTILS_EXTENSION_NAME )
#else
                if( extensionName == VK_EXT_DEBUG_UTILS_EXTENSION_NAME &&
                    ( jahPassLabelsRequested() || VulkanDevice::msDeviceFaultAllowed ) )
#endif
                    enabledExtensions.push_back( VK_EXT_DEBUG_UTILS_EXTENSION_NAME );
                if( extensionName == VK_KHR_GET_PHYSICAL_DEVICE_PROPERTIES_2_EXTENSION_NAME )
                    enabledExtensions.push_back(
                        VK_KHR_GET_PHYSICAL_DEVICE_PROPERTIES_2_EXTENSION_NAME );
                // Jahshaka (VR-START-1): THE OPENXR INTEROP SET, instance half. What
                // XR_KHR_vulkan_enable's xrGetVulkanInstanceExtensionsKHR asks of the
                // application (Monado 25 and WiVRn 26 both list exactly these three plus
                // get_physical_device_properties2, above). Enabled whenever the loader
                // advertises them, so a desktop-booted engine can bind an XrSession later
                // in the same process — VR is no longer decided at boot.
                if( extensionName == VK_KHR_EXTERNAL_MEMORY_CAPABILITIES_EXTENSION_NAME )
                    enabledExtensions.push_back( VK_KHR_EXTERNAL_MEMORY_CAPABILITIES_EXTENSION_NAME );
                if( extensionName == VK_KHR_EXTERNAL_SEMAPHORE_CAPABILITIES_EXTENSION_NAME )
                    enabledExtensions.push_back(
                        VK_KHR_EXTERNAL_SEMAPHORE_CAPABILITIES_EXTENSION_NAME );
                if( extensionName == VK_KHR_EXTERNAL_FENCE_CAPABILITIES_EXTENSION_NAME )
                    enabledExtensions.push_back( VK_KHR_EXTERNAL_FENCE_CAPABILITIES_EXTENSION_NAME );
#ifdef VK_KHR_portability_enumeration
                // Portability drivers (MoltenVK on macOS) are hidden by the loader
                // unless this extension + the matching create flag are used;
                // vkCreateInstance otherwise fails with VK_ERROR_INCOMPATIBLE_DRIVER.
                // Availability-gated: no-op on conformant desktop drivers.
                if( extensionName == VK_KHR_PORTABILITY_ENUMERATION_EXTENSION_NAME )
                    enabledExtensions.push_back( VK_KHR_PORTABILITY_ENUMERATION_EXTENSION_NAME );
#endif
            }

            // Enable supported layers we may want
            for( auto &layer : availableLayers )
            {
                const String layerName = layer.layerName;
#if OGRE_DEBUG_MODE >= OGRE_DEBUG_HIGH
                if( layerName == "VK_LAYER_KHRONOS_validation" )
                {
                    enabledLayers.push_back( "VK_LAYER_KHRONOS_validation" );
                    hasValidationLayers = true;
                }
#endif
            }
#if OGRE_DEBUG_MODE >= OGRE_DEBUG_HIGH
            if( !hasValidationLayers )
            {
                LogManager::getSingleton().logMessage(
                    "WARNING: VK_LAYER_KHRONOS_validation layer not present. "
                    "Extension " VK_EXT_DEBUG_MARKER_EXTENSION_NAME " not found",
                    LML_CRITICAL );
            }
#endif
        }
        else  // externalInstance
        {
            // Filter wrongly-provided extensions
            std::set<String> extensions;
            for( auto &ext : availableExtensions )
                extensions.insert( ext.extensionName );
            auto extFilter = [&extensions]( const VkExtensionProperties &elem ) {
                if( extensions.find( elem.extensionName ) != extensions.end() )
                    return false;
                LogManager::getSingleton().logMessage(
                    "Vulkan: [INFO] External Instance claims extension " + String( elem.extensionName ) +
                    " is present but it's not. This is normal. Ignoring." );
                return true;
            };
            FastArray<VkExtensionProperties> &eix = externalInstance->instanceExtensions;
            eix.resize( size_t( std::remove_if( eix.begin(), eix.end(), extFilter ) - eix.begin() ) );
            availableExtensions = eix;
            for( const VkExtensionProperties &ext : eix )
                enabledExtensions.push_back( ext.extensionName );

            // Filter wrongly-provided layers
            std::set<String> layers;
            for( const VkLayerProperties &layer : availableLayers )
                layers.insert( layer.layerName );
            auto layerFilter = [&layers]( const VkLayerProperties &elem ) {
                if( layers.find( elem.layerName ) != layers.end() )
                    return false;
                LogManager::getSingleton().logMessage(
                    "Vulkan: [INFO] External Instance claims layer " + String( elem.layerName ) +
                    " is present but it's not. This is normal. Ignoring." );
                return true;
            };
            FastArray<VkLayerProperties> &eil = externalInstance->instanceLayers;
            eil.resize( size_t( std::remove_if( eil.begin(), eil.end(), layerFilter ) - eil.begin() ) );
            availableLayers = eil;
            for( VkLayerProperties &layer : eil )
                enabledLayers.push_back( layer.layerName );

#if OGRE_DEBUG_MODE >= OGRE_DEBUG_HIGH
            if( layers.find( "VK_LAYER_KHRONOS_validation" ) != layers.end() )
                hasValidationLayers = true;
#endif
        }

        // sort enabled extensions and layers and relocate to heap memory
        static String enabledExtensionsHost, enabledLayersHost;
        sortAndRelocate( enabledExtensions, enabledExtensionsHost );
        sortAndRelocate( enabledLayers, enabledLayersHost );
    }
    //-------------------------------------------------------------------------
    bool VulkanInstance::hasExtension( const char *extension )
    {
        auto itor = std::lower_bound( enabledExtensions.begin(), enabledExtensions.end(), extension,
                                      StrCmpLess );
        return itor != enabledExtensions.end() && 0 == strcmp( *itor, extension );
    }
    //-------------------------------------------------------------------------
    bool VulkanInstance::jahPassLabelsRequested()
    {
        // Read once per process: the instance is created before any frame and the answer
        // must not change under a live device (the labels' function pointers are loaded
        // with the instance).
        static const bool requested = []()
        {
            const char *v = getenv( "JAH_VK_PASS_LABELS" );
            return v && *v && strcmp( v, "0" ) != 0;
        }();
        return requested;
    }
    //-------------------------------------------------------------------------
    VulkanInstance::VulkanInstance( const String &appName, VulkanExternalInstance *externalInstance,
                                    PFN_vkDebugReportCallbackEXT debugCallback,
                                    RenderSystem *renderSystem ) :
        mVkInstance( externalInstance ? externalInstance->instance : nullptr ),
        mVkInstanceIsExternal( externalInstance && externalInstance->instance ),
        mApiVersion( 0u ),
        CreateDebugReportCallback( 0 ),
        DestroyDebugReportCallback( 0 ),
        mDebugReportCallback( 0 ),
        CmdBeginDebugUtilsLabelEXT( 0 ),
        CmdEndDebugUtilsLabelEXT( 0 )
    {
        // Log enabled extensions and layers here, so it would be repeated each VkInstance recreation
        String prefix = mVkInstanceIsExternal ? "Vulkan: Externally requested instance extension: "
                                              : "Vulkan: Requesting instance extension: ";
        for( auto &ext : enabledExtensions )
            LogManager::getSingleton().logMessage( prefix + ext );

        prefix = mVkInstanceIsExternal ? "Vulkan: Externally requested instance layer: "
                                       : "Vulkan: Requesting instance layer: ";
        for( auto &layer : enabledLayers )
            LogManager::getSingleton().logMessage( prefix + layer );

        // Create VkInstance if not externally provided
        if( !mVkInstanceIsExternal )
        {
            VkApplicationInfo appInfo;
            makeVkStruct( appInfo, VK_STRUCTURE_TYPE_APPLICATION_INFO );
            if( !appName.empty() )
                appInfo.pApplicationName = appName.c_str();
            appInfo.pEngineName = "Ogre3D Vulkan Engine";
            appInfo.engineVersion = OGRE_VERSION;
            // Jahshaka (fork d014b064f (was 0038)): ask for Vulkan 1.2 when the LOADER can give
            // it. VK_KHR_acceleration_structure and VK_KHR_ray_query are only usable
            // above 1.0, and the instance's apiVersion is the ceiling for the whole
            // process. vkEnumerateInstanceVersion is itself a 1.1 entry point, so a
            // 1.0 loader (or a null return) keeps the historical 1.0.2 exactly.
            //
            // Jahshaka: THE VERSION IS NO LONGER THE RAY TIER'S PROPERTY. It used to be
            // raised only when rays were wanted, which quietly made buffer device
            // addresses - a plain buffer feature, promoted to core in 1.2 and needed by
            // the voxelizer on every device - a thing that existed only in a
            // ray-tracing process. A 1.0 instance cannot enable
            // VK_KHR_buffer_device_address without dragging in its 1.0 dependency
            // chain (get_physical_device_properties2 + device_group), so the honest fix
            // is to take the version the loader offers and let each FEATURE be gated on
            // itself.
            appInfo.apiVersion = VK_MAKE_VERSION( 1, 0, 2 );
            {
                PFN_vkEnumerateInstanceVersion enumerateInstanceVersion =
                    (PFN_vkEnumerateInstanceVersion)vkGetInstanceProcAddr(
                        VK_NULL_HANDLE, "vkEnumerateInstanceVersion" );
                if( enumerateInstanceVersion )
                {
                    uint32_t loaderVersion = 0u;
                    if( enumerateInstanceVersion( &loaderVersion ) == VK_SUCCESS &&
                        loaderVersion >= VK_API_VERSION_1_2 )
                    {
                        appInfo.apiVersion = VK_API_VERSION_1_2;
                    }
                }
            }
            LogManager::getSingleton().logMessage(
                "Vulkan: Instance apiVersion " +
                StringConverter::toString( VK_VERSION_MAJOR( appInfo.apiVersion ) ) + "." +
                StringConverter::toString( VK_VERSION_MINOR( appInfo.apiVersion ) ) );
            mApiVersion = appInfo.apiVersion;

            VkInstanceCreateInfo createInfo;
            makeVkStruct( createInfo, VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO );
            createInfo.pApplicationInfo = &appInfo;
            createInfo.enabledLayerCount = static_cast<uint32>( enabledLayers.size() );
            createInfo.ppEnabledLayerNames = enabledLayers.begin();
            createInfo.enabledExtensionCount = static_cast<uint32>( enabledExtensions.size() );
            createInfo.ppEnabledExtensionNames = enabledExtensions.begin();
#ifdef VK_KHR_portability_enumeration
            // Must accompany VK_KHR_portability_enumeration (see extension loop above).
            for( const char *ext : enabledExtensions )
            {
                if( !strcmp( ext, VK_KHR_PORTABILITY_ENUMERATION_EXTENSION_NAME ) )
                    createInfo.flags |= VK_INSTANCE_CREATE_ENUMERATE_PORTABILITY_BIT_KHR;
            }
#endif

            // Workaround: skip following code on Android as it causes crash in vkCreateInstance() on
            // Android Emulator 35.1.4, macOS 14.4.1, M1 Pro, despite declared support for rev.10
            // VK_EXT_debug_report
#if OGRE_DEBUG_MODE >= OGRE_DEBUG_HIGH && !defined OGRE_VULKAN_WINDOW_ANDROID
            // This is info for a temp callback to use during CreateInstance.
            // After the instance is created, we use the instance-based
            // function to register the final callback.
            VkDebugReportCallbackCreateInfoEXT debugCb;
            makeVkStruct( debugCb, VK_STRUCTURE_TYPE_DEBUG_REPORT_CREATE_INFO_EXT );
            debugCb.pfnCallback = debugCallback;
            debugCb.flags = VK_DEBUG_REPORT_ERROR_BIT_EXT | VK_DEBUG_REPORT_WARNING_BIT_EXT;
            debugCb.pUserData = renderSystem;
            createInfo.pNext = &debugCb;
#endif

            VkResult result = vkCreateInstance( &createInfo, 0, &mVkInstance );
            checkVkResult( nullptr, result, "vkCreateInstance" );
        }

#if OGRE_DEBUG_MODE >= OGRE_DEBUG_MEDIUM
        initDebugFeatures( debugCallback, renderSystem, renderSystem->getRenderDocApi() );
#else
        if( jahPassLabelsRequested() )
            initDebugFeatures( debugCallback, renderSystem, renderSystem->getRenderDocApi() );
#endif
        // Jahshaka (THE DEVICE FAULT REPORT): the host's address-binding receiver, from the first bind on.
        if( msJahAddressBindingCallback && VulkanDevice::msDeviceFaultAllowed &&
            hasExtension( VK_EXT_DEBUG_UTILS_EXTENSION_NAME ) )
        {
            PFN_vkCreateDebugUtilsMessengerEXT createMessenger =
                (PFN_vkCreateDebugUtilsMessengerEXT)vkGetInstanceProcAddr( mVkInstance,
                                                                           "vkCreateDebugUtilsMessengerEXT" );
            if( createMessenger )
            {
                VkDebugUtilsMessengerCreateInfoEXT mci;
                makeVkStruct( mci, VK_STRUCTURE_TYPE_DEBUG_UTILS_MESSENGER_CREATE_INFO_EXT );
                mci.messageSeverity = VK_DEBUG_UTILS_MESSAGE_SEVERITY_VERBOSE_BIT_EXT |
                                      VK_DEBUG_UTILS_MESSAGE_SEVERITY_INFO_BIT_EXT |
                                      VK_DEBUG_UTILS_MESSAGE_SEVERITY_WARNING_BIT_EXT |
                                      VK_DEBUG_UTILS_MESSAGE_SEVERITY_ERROR_BIT_EXT;
                mci.messageType = VK_DEBUG_UTILS_MESSAGE_TYPE_DEVICE_ADDRESS_BINDING_BIT_EXT;
                mci.pfnUserCallback = msJahAddressBindingCallback;
                mci.pUserData = msJahAddressBindingUserData;
                if( createMessenger( mVkInstance, &mci, 0, &mJahAddressBindingMessenger ) != VK_SUCCESS )
                    mJahAddressBindingMessenger = VK_NULL_HANDLE;
            }
        }
        initPhysicalDeviceList();
    }
    //-------------------------------------------------------------------------
    VulkanInstance::~VulkanInstance()
    {
        if( mJahAddressBindingMessenger )
        {
            PFN_vkDestroyDebugUtilsMessengerEXT destroyMessenger =
                (PFN_vkDestroyDebugUtilsMessengerEXT)vkGetInstanceProcAddr( mVkInstance,
                                                                            "vkDestroyDebugUtilsMessengerEXT" );
            if( destroyMessenger )
                destroyMessenger( mVkInstance, mJahAddressBindingMessenger, 0 );
            mJahAddressBindingMessenger = VK_NULL_HANDLE;
        }
        if( mDebugReportCallback )
        {
            DestroyDebugReportCallback( mVkInstance, mDebugReportCallback, 0 );
            mDebugReportCallback = 0;
        }

        if( mVkInstance && !mVkInstanceIsExternal )
        {
            vkDestroyInstance( mVkInstance, 0 );
            mVkInstance = 0;
        }
    }
    //-------------------------------------------------------------------------
    void VulkanInstance::initDebugFeatures( PFN_vkDebugReportCallbackEXT callback, void *userdata,
                                            bool hasRenderDocApi )
    {
#if OGRE_DEBUG_MODE >= OGRE_DEBUG_HIGH  // VK_EXT_debug_report, instance debug callback
        if( !mDebugReportCallback )
        {
            CreateDebugReportCallback = (PFN_vkCreateDebugReportCallbackEXT)vkGetInstanceProcAddr(
                mVkInstance, "vkCreateDebugReportCallbackEXT" );
            DestroyDebugReportCallback = (PFN_vkDestroyDebugReportCallbackEXT)vkGetInstanceProcAddr(
                mVkInstance, "vkDestroyDebugReportCallbackEXT" );
            if( !CreateDebugReportCallback )
            {
                LogManager::getSingleton().logMessage(
                    "Vulkan: GetProcAddr: Unable to find vkCreateDebugReportCallbackEXT. "
                    "Debug reporting won't be available" );
                return;
            }
            if( !DestroyDebugReportCallback )
            {
                LogManager::getSingleton().logMessage(
                    "Vulkan: GetProcAddr: Unable to find vkDestroyDebugReportCallbackEXT. "
                    "Debug reporting won't be available" );
                return;
            }

            VkDebugReportCallbackCreateInfoEXT dbgCreateInfo;
            makeVkStruct( dbgCreateInfo, VK_STRUCTURE_TYPE_DEBUG_REPORT_CREATE_INFO_EXT );
            dbgCreateInfo.pfnCallback = callback;
            dbgCreateInfo.flags = VK_DEBUG_REPORT_ERROR_BIT_EXT | VK_DEBUG_REPORT_WARNING_BIT_EXT |
                                  VK_DEBUG_REPORT_PERFORMANCE_WARNING_BIT_EXT;
            dbgCreateInfo.pUserData = userdata;
            VkResult result =
                CreateDebugReportCallback( mVkInstance, &dbgCreateInfo, 0, &mDebugReportCallback );
            checkVkResult( nullptr, result, "vkCreateDebugReportCallbackEXT" );
        }
#endif

        // VK_EXT_debug_utils, command buffer labels: compiled in at every debug mode; the
        // caller decides (OGRE_DEBUG_MODE >= MEDIUM, or the runtime switch).
        if( !CmdBeginDebugUtilsLabelEXT && !CmdEndDebugUtilsLabelEXT )
        {
            bool bAllow_VK_EXT_debug_utils = false;
            if( hasRenderDocApi )
            {
                // RenderDoc fixes VK_EXT_debug_utils even in older SDKs
                bAllow_VK_EXT_debug_utils = true;
            }
            else
            {
                // vkEnumerateInstanceVersion is available since Vulkan 1.1
                PFN_vkEnumerateInstanceVersion enumerateInstanceVersion =
                    (PFN_vkEnumerateInstanceVersion)vkGetInstanceProcAddr(
                        0, "vkEnumerateInstanceVersion" );
                if( enumerateInstanceVersion )
                {
                    uint32_t apiVersion;
                    VkResult result = enumerateInstanceVersion( &apiVersion );
                    if( result == VK_SUCCESS && apiVersion >= VK_MAKE_VERSION( 1, 1, 114 ) )
                    {
                        // Loader version < 1.1.114 is blacklisted as it will just crash.
                        // See https://github.com/KhronosGroup/Vulkan-ValidationLayers/issues/258
                        bAllow_VK_EXT_debug_utils =
                            VulkanInstance::hasExtension( VK_EXT_DEBUG_UTILS_EXTENSION_NAME );
                    }
                }
            }

            if( bAllow_VK_EXT_debug_utils )
            {
                // Use VK_EXT_debug_utils.
                CmdBeginDebugUtilsLabelEXT = (PFN_vkCmdBeginDebugUtilsLabelEXT)vkGetInstanceProcAddr(
                    mVkInstance, "vkCmdBeginDebugUtilsLabelEXT" );
                CmdEndDebugUtilsLabelEXT = (PFN_vkCmdEndDebugUtilsLabelEXT)vkGetInstanceProcAddr(
                    mVkInstance, "vkCmdEndDebugUtilsLabelEXT" );
            }
        }
    }
    //-------------------------------------------------------------------------
    void VulkanInstance::initPhysicalDeviceList()
    {
        LogManager::getSingleton().logMessage( "Vulkan: Device detection starts" );

        // enumerate physical devices - list never changes for the same VkInstance
        FastArray<VkPhysicalDevice> devices;
        uint32 numDevices = 0u;
        VkResult result = vkEnumeratePhysicalDevices( mVkInstance, &numDevices, NULL );
        checkVkResult( nullptr, result, "vkEnumeratePhysicalDevices" );

        devices.resize( numDevices );
        result = vkEnumeratePhysicalDevices( mVkInstance, &numDevices, devices.begin() );
        checkVkResult( nullptr, result, "vkEnumeratePhysicalDevices" );

        if( numDevices == 0u )
        {
            OGRE_EXCEPT( Exception::ERR_RENDERINGAPI_ERROR, "No Vulkan devices found.",
                         "VulkanRenderSystem::getVkPhysicalDevices" );
        }

        PFN_vkGetPhysicalDeviceProperties2KHR GetPhysicalDeviceProperties2 = 0;
        if( hasExtension( VK_KHR_GET_PHYSICAL_DEVICE_PROPERTIES_2_EXTENSION_NAME ) )
            GetPhysicalDeviceProperties2 = (PFN_vkGetPhysicalDeviceProperties2KHR)vkGetInstanceProcAddr(
                mVkInstance, "vkGetPhysicalDeviceProperties2KHR" );

        // assign unique names, allowing reordering/inserting/removing
        map<String, unsigned>::type sameNameCounter;
        mVulkanPhysicalDevices.clear();
        mVulkanPhysicalDevices.reserve( devices.size() );
        for( VkPhysicalDevice device : devices )
        {
            VkPhysicalDeviceProperties deviceProps;
            vkGetPhysicalDeviceProperties( device, &deviceProps );

            String name( deviceProps.deviceName );
            unsigned sameNameIndex = sameNameCounter[name]++;  // inserted entry is zero-initialized
            if( sameNameIndex != 0 )
                name += " (" + Ogre::StringConverter::toString( sameNameIndex + 1 ) + ")";

            // { deviceLUID, 0 } on Windows, deviceUUID or name hash otherwise
            uint64 uid[2] = {};
            VkDriverId driverID = VkDriverId( 0 );
            if( GetPhysicalDeviceProperties2 && deviceProps.apiVersion >= VK_API_VERSION_1_2 )
            {
                // VkPhysicalDeviceIDProperties requires enabled VK_KHR_EXTERNAL_xxx extensions
                VkPhysicalDeviceProperties2 deviceProps2;
                VkPhysicalDeviceVulkan11Properties vulkan11Props;  // requires VK_API_VERSION_1_2
                VkPhysicalDeviceDriverProperties driverProps;      // requires VK_API_VERSION_1_2
                makeVkStruct( deviceProps2, VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2 );
                makeVkStruct( vulkan11Props, VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_PROPERTIES );
                makeVkStruct( driverProps, VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DRIVER_PROPERTIES );
                deviceProps2.pNext = &vulkan11Props;
                vulkan11Props.pNext = &driverProps;
                GetPhysicalDeviceProperties2( device, &deviceProps2 );
                if( vulkan11Props.deviceLUIDValid )
                    memcpy( uid, vulkan11Props.deviceLUID, VK_LUID_SIZE );
                else
                    memcpy( uid, vulkan11Props.deviceUUID, VK_UUID_SIZE );
                driverID = driverProps.driverID;
            }
            else
            {
                OGRE_HASH128_FUNC( name.c_str(), (int)name.size(), IdString::Seed, uid );
            }

            LogManager::getSingleton().logMessage( "Vulkan: \"" + name + "\"" );
            mVulkanPhysicalDevices.push_back(
                { device, { uid[0], uid[1] }, driverID, deviceProps.apiVersion, name } );
        }

        LogManager::getSingleton().logMessage( "Vulkan: Device detection ends" );
    }
    //-------------------------------------------------------------------------
    const VulkanPhysicalDevice *VulkanInstance::findByName( const String &name ) const
    {
        // return requested device
        if( !name.empty() )
        {
            for( const VulkanPhysicalDevice &elem : mVulkanPhysicalDevices )
            {
                if( elem.title == name )
                    return &elem;
            }
        }

        // return default device
        if( !mVulkanPhysicalDevices.empty() )
            return &mVulkanPhysicalDevices[0];

        return nullptr;
    }
    //-------------------------------------------------------------------------
    //-------------------------------------------------------------------------
    //-------------------------------------------------------------------------
    VulkanDevice::VulkanDevice( VulkanRenderSystem *renderSystem ) :
        mInstance( 0 ),
        mPhysicalDevice( 0 ),
        mDevice( 0 ),
        mPipelineCache( 0 ),
        mPresentQueue( 0 ),
        mAsyncCompute( 0 ),
        mJahRecordQueue( &mGraphicsQueue ),
        mJahInBracket( false ),
        mJahRoutedCopy( 0u ),
        mJahShareFamilyCount( 0u ),
        mVaoManager( 0 ),
        mRenderSystem( renderSystem ),
        mSupportedStages( 0xFFFFFFFF ),
        mDeviceLostReason( VK_SUCCESS ),
        mIsExternal( false ),
        mOutOfMemoryFailures( 0u )
    {
    }
    //-------------------------------------------------------------------------
    void VulkanDevice::_notifyOutOfMemory( const String &description )
    {
        {
            std::lock_guard<std::mutex> lock( mLastOutOfMemoryMutex );
            mLastOutOfMemory = description;
        }
        ++mOutOfMemoryFailures;
    }
    //-------------------------------------------------------------------------
    String VulkanDevice::getLastOutOfMemory() const
    {
        std::lock_guard<std::mutex> lock( mLastOutOfMemoryMutex );
        return mLastOutOfMemory;
    }
    //-------------------------------------------------------------------------
    VulkanDevice::~VulkanDevice() { destroy(); }
    //-------------------------------------------------------------------------
    void VulkanDevice::destroy()
    {
        if( mDevice )
        {
            // NOT ON A LOST DEVICE (Jahshaka fork d014b064f+1bccc3f93 (was 0072)). The spec says this
            // returns VK_ERROR_DEVICE_LOST; this driver may instead block until a
            // hung channel is reclaimed, which after an Xid 109 is not bounded.
            // Everything submitted is finished by definition once the device is
            // lost, so there is nothing to wait for.
            if( !isDeviceLost() )
                vkDeviceWaitIdle( mDevice );  // intentionally ignore result in destroy()

            // Jahshaka (ENGINE-UPGRADE-ASYNC): the Component's semaphores die with the device.
            if( mAsyncCompute )
            {
                mAsyncCompute->_destroy();
                delete mAsyncCompute;
                mAsyncCompute = 0;
            }

            mGraphicsQueue.destroy();
            destroyQueues( mComputeQueues );
            destroyQueues( mTransferQueues );

            if( mPipelineCache )
            {
                vkDestroyPipelineCache( mDevice, mPipelineCache, nullptr );
                mPipelineCache = 0;
            }

#ifdef OGRE_VULKAN_USE_SWAPPY
            SwappyVk_destroyDevice( mDevice );
#endif
            if( !mIsExternal )
                vkDestroyDevice( mDevice, 0 );

            mDevice = 0;
        }
    }
    //-------------------------------------------------------------------------
    void VulkanDevice::fillDeviceFeatures()
    {
        // Jahshaka (fork d014b064f+1bccc3f93 (was 0068)): the body lives in fillDeviceFeaturesFor below.
        fillDeviceFeaturesFor( mPhysicalDevice, mDeviceFeatures );
    }
    //-------------------------------------------------------------------------
    void VulkanDevice::fillDeviceFeaturesFor( VkPhysicalDevice physicalDevice,
                                              VkPhysicalDeviceFeatures &outFeatures )
    {
#define VK_DEVICEFEATURE_ENABLE_IF( x ) \
    if( features.x ) \
    outFeatures.x = features.x

        VkPhysicalDeviceFeatures features;
        vkGetPhysicalDeviceFeatures( physicalDevice, &features );

        // Don't opt in to features we don't want / need.
        memset( &outFeatures, 0, sizeof( outFeatures ) );
        // VK_DEVICEFEATURE_ENABLE_IF( robustBufferAccess );
        VK_DEVICEFEATURE_ENABLE_IF( fullDrawIndexUint32 );
        VK_DEVICEFEATURE_ENABLE_IF( imageCubeArray );
        VK_DEVICEFEATURE_ENABLE_IF( independentBlend );
        VK_DEVICEFEATURE_ENABLE_IF( geometryShader );
        VK_DEVICEFEATURE_ENABLE_IF( tessellationShader );
        VK_DEVICEFEATURE_ENABLE_IF( sampleRateShading );
        VK_DEVICEFEATURE_ENABLE_IF( dualSrcBlend );
        // VK_DEVICEFEATURE_ENABLE_IF( logicOp );
        VK_DEVICEFEATURE_ENABLE_IF( multiDrawIndirect );
        VK_DEVICEFEATURE_ENABLE_IF( drawIndirectFirstInstance );
        VK_DEVICEFEATURE_ENABLE_IF( depthClamp );
        VK_DEVICEFEATURE_ENABLE_IF( depthBiasClamp );
        VK_DEVICEFEATURE_ENABLE_IF( fillModeNonSolid );
        VK_DEVICEFEATURE_ENABLE_IF( depthBounds );
        // VK_DEVICEFEATURE_ENABLE_IF( wideLines );
        // VK_DEVICEFEATURE_ENABLE_IF( largePoints );
        VK_DEVICEFEATURE_ENABLE_IF( alphaToOne );
        VK_DEVICEFEATURE_ENABLE_IF( multiViewport );
        VK_DEVICEFEATURE_ENABLE_IF( samplerAnisotropy );
        VK_DEVICEFEATURE_ENABLE_IF( textureCompressionETC2 );
        VK_DEVICEFEATURE_ENABLE_IF( textureCompressionASTC_LDR );
        VK_DEVICEFEATURE_ENABLE_IF( textureCompressionBC );
        // VK_DEVICEFEATURE_ENABLE_IF( occlusionQueryPrecise );
        // VK_DEVICEFEATURE_ENABLE_IF( pipelineStatisticsQuery );
        VK_DEVICEFEATURE_ENABLE_IF( vertexPipelineStoresAndAtomics );
        VK_DEVICEFEATURE_ENABLE_IF( fragmentStoresAndAtomics );
        VK_DEVICEFEATURE_ENABLE_IF( shaderTessellationAndGeometryPointSize );
        VK_DEVICEFEATURE_ENABLE_IF( shaderImageGatherExtended );
        VK_DEVICEFEATURE_ENABLE_IF( shaderStorageImageExtendedFormats );
        VK_DEVICEFEATURE_ENABLE_IF( shaderStorageImageMultisample );
        VK_DEVICEFEATURE_ENABLE_IF( shaderStorageImageReadWithoutFormat );
        VK_DEVICEFEATURE_ENABLE_IF( shaderStorageImageWriteWithoutFormat );
        VK_DEVICEFEATURE_ENABLE_IF( shaderUniformBufferArrayDynamicIndexing );
        VK_DEVICEFEATURE_ENABLE_IF( shaderSampledImageArrayDynamicIndexing );
        VK_DEVICEFEATURE_ENABLE_IF( shaderStorageBufferArrayDynamicIndexing );
        VK_DEVICEFEATURE_ENABLE_IF( shaderStorageImageArrayDynamicIndexing );
        VK_DEVICEFEATURE_ENABLE_IF( shaderClipDistance );
        VK_DEVICEFEATURE_ENABLE_IF( shaderCullDistance );
        // VK_DEVICEFEATURE_ENABLE_IF( shaderFloat64 );
        // VK_DEVICEFEATURE_ENABLE_IF( shaderInt64 );
        VK_DEVICEFEATURE_ENABLE_IF( shaderInt16 );
        // VK_DEVICEFEATURE_ENABLE_IF( shaderResourceResidency );
        VK_DEVICEFEATURE_ENABLE_IF( shaderResourceMinLod );
        // VK_DEVICEFEATURE_ENABLE_IF( sparseBinding );
        // VK_DEVICEFEATURE_ENABLE_IF( sparseResidencyBuffer );
        // VK_DEVICEFEATURE_ENABLE_IF( sparseResidencyImage2D );
        // VK_DEVICEFEATURE_ENABLE_IF( sparseResidencyImage3D );
        // VK_DEVICEFEATURE_ENABLE_IF( sparseResidency2Samples );
        // VK_DEVICEFEATURE_ENABLE_IF( sparseResidency4Samples );
        // VK_DEVICEFEATURE_ENABLE_IF( sparseResidency8Samples );
        // VK_DEVICEFEATURE_ENABLE_IF( sparseResidency16Samples );
        // VK_DEVICEFEATURE_ENABLE_IF( sparseResidencyAliased );
        VK_DEVICEFEATURE_ENABLE_IF( variableMultisampleRate );
        // VK_DEVICEFEATURE_ENABLE_IF( inheritedQueries );
    }
    //-------------------------------------------------------------------------
    bool VulkanDevice::buildFeatureChain(
        VkInstance instance, VkPhysicalDevice physicalDevice,
        const FastArray<IdString> &sortedDeviceExtensions,
        VkPhysicalDeviceFeatures2 &deviceFeatures2,
        VkPhysicalDevice16BitStorageFeatures &device16BitStorageFeatures,
        VkPhysicalDeviceShaderFloat16Int8Features &deviceShaderFloat16Int8Features,
        VkPhysicalDevicePipelineCreationCacheControlFeaturesEXT &deviceCacheControlFeatures,
        VkPhysicalDeviceMultiviewFeatures &deviceMultiviewFeatures,
        RayQueryVkFeatures &rayQueryFeatures, ExtraVkFeatures &outExtraFeatures,
        uint32 instanceApiVersion, VkPhysicalDeviceTimelineSemaphoreFeatures &timelineFeatures )
    {
        // Jahshaka (fork d014b064f+1bccc3f93 (was 0068)): this WAS fillDeviceFeatures2()'s body. It is a
        // static now, over an explicitly given extension list, because the OpenXR route
        // must build the very same chain BEFORE any VulkanDevice exists - and because a
        // second, hand-copied chain would be a workaround with a shelf life.
        if( !VulkanInstance::hasExtension( VK_KHR_GET_PHYSICAL_DEVICE_PROPERTIES_2_EXTENSION_NAME ) )
            return false;

        // The member hasDeviceExtension() over a list we were handed.
        auto hasExt = [&sortedDeviceExtensions]( const IdString extension ) {
            FastArray<IdString>::const_iterator itor = std::lower_bound(
                sortedDeviceExtensions.begin(), sortedDeviceExtensions.end(), extension );
            return itor != sortedDeviceExtensions.end() && *itor == extension;
        };

        makeVkStruct( deviceFeatures2, VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2 );
        makeVkStruct( device16BitStorageFeatures,
                      VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_16BIT_STORAGE_FEATURES );
        makeVkStruct( deviceShaderFloat16Int8Features,
                      VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_FLOAT16_INT8_FEATURES );
        makeVkStruct( deviceCacheControlFeatures,
                      VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PIPELINE_CREATION_CACHE_CONTROL_FEATURES_EXT );
        makeVkStruct( deviceMultiviewFeatures, VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MULTIVIEW_FEATURES );

        PFN_vkGetPhysicalDeviceFeatures2KHR GetPhysicalDeviceFeatures2KHR =
            (PFN_vkGetPhysicalDeviceFeatures2KHR)vkGetInstanceProcAddr(
                instance, "vkGetPhysicalDeviceFeatures2KHR" );

        void **lastNext = &deviceFeatures2.pNext;
        if( hasExt( VK_KHR_16BIT_STORAGE_EXTENSION_NAME ) )
        {
            *lastNext = &device16BitStorageFeatures;
            lastNext = &device16BitStorageFeatures.pNext;
        }
        if( hasExt( VK_KHR_SHADER_FLOAT16_INT8_EXTENSION_NAME ) )
        {
            *lastNext = &deviceShaderFloat16Int8Features;
            lastNext = &deviceShaderFloat16Int8Features.pNext;
        }
        if( hasExt( VK_EXT_PIPELINE_CREATION_CACHE_CONTROL_EXTENSION_NAME ) )
        {
            *lastNext = &deviceCacheControlFeatures;
            lastNext = &deviceCacheControlFeatures.pNext;
        }
        // MULTIVIEW (VK_KHR_multiview; core in Vulkan 1.1, requested as the extension so a 1.0
        // instance gets it too): chained on the extension it belongs to.
        if( hasExt( VK_KHR_MULTIVIEW_EXTENSION_NAME ) )
        {
            *lastNext = &deviceMultiviewFeatures;
            lastNext = &deviceMultiviewFeatures.pNext;
        }

        // Jahshaka (fork d014b064f (was 0038)): the ray-query feature structs. Chained only
        // when every extension they belong to was requested; the structs live on the
        // device object so the chain survives until vkCreateDevice reads it.
        memset( &rayQueryFeatures, 0, sizeof( rayQueryFeatures ) );
        makeVkStruct( rayQueryFeatures.accelStruct,
                      VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ACCELERATION_STRUCTURE_FEATURES_KHR );
        makeVkStruct( rayQueryFeatures.rayQuery,
                      VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_RAY_QUERY_FEATURES_KHR );
        makeVkStruct( rayQueryFeatures.bufferDeviceAddress,
                      VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_BUFFER_DEVICE_ADDRESS_FEATURES );
        makeVkStruct( rayQueryFeatures.descriptorIndexing,
                      VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DESCRIPTOR_INDEXING_FEATURES );
        const bool bWantBufferDeviceAddress =
            hasExt( VK_KHR_BUFFER_DEVICE_ADDRESS_EXTENSION_NAME );
        const bool bWantRayQuery =
            hasExt( VK_KHR_ACCELERATION_STRUCTURE_EXTENSION_NAME ) &&
            hasExt( VK_KHR_RAY_QUERY_EXTENSION_NAME ) &&
            hasExt( VK_KHR_DEFERRED_HOST_OPERATIONS_EXTENSION_NAME ) &&
            bWantBufferDeviceAddress &&
            hasExt( VK_EXT_DESCRIPTOR_INDEXING_EXTENSION_NAME );
        if( bWantRayQuery )
        {
            *lastNext = &rayQueryFeatures.accelStruct;
            lastNext = &rayQueryFeatures.accelStruct.pNext;
            *lastNext = &rayQueryFeatures.rayQuery;
            lastNext = &rayQueryFeatures.rayQuery.pNext;
            *lastNext = &rayQueryFeatures.descriptorIndexing;
            lastNext = &rayQueryFeatures.descriptorIndexing.pNext;
        }
        // Jahshaka: chained on ITS OWN extension, so a device without ray query still gets
        // addresses (the voxelizer reads the vertex/index pools through them).
        if( bWantBufferDeviceAddress )
        {
            *lastNext = &rayQueryFeatures.bufferDeviceAddress;
            lastNext = &rayQueryFeatures.bufferDeviceAddress.pNext;
        }

        // Jahshaka (ENGINE-UPGRADE-ASYNC): TIMELINE SEMAPHORES, core in Vulkan 1.2 -- chained
        // only when both the instance and the device are 1.2 (no KHR fallback: a device
        // without them runs the async compute queue's in-order arm).
        memset( &timelineFeatures, 0, sizeof( timelineFeatures ) );
        makeVkStruct( timelineFeatures, VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_TIMELINE_SEMAPHORE_FEATURES );
        bool bWantTimeline = false;
        {
            VkPhysicalDeviceProperties props;
            vkGetPhysicalDeviceProperties( physicalDevice, &props );
            bWantTimeline = instanceApiVersion >= VK_API_VERSION_1_2 &&
                            props.apiVersion >= VK_API_VERSION_1_2;
        }
        if( bWantTimeline )
        {
            *lastNext = &timelineFeatures;
            lastNext = &timelineFeatures.pNext;
        }

        GetPhysicalDeviceFeatures2KHR( physicalDevice, &deviceFeatures2 );
        outExtraFeatures.storageInputOutput16 = device16BitStorageFeatures.storageInputOutput16;
        outExtraFeatures.shaderFloat16 = deviceShaderFloat16Int8Features.shaderFloat16;
        outExtraFeatures.shaderInt8 = deviceShaderFloat16Int8Features.shaderInt8;
        outExtraFeatures.pipelineCreationCacheControl =
            deviceCacheControlFeatures.pipelineCreationCacheControl;
        // The query FILLED the struct with everything the driver can do, and the chain goes
        // straight to vkCreateDevice: keep `multiview` alone. Its geometry/tessellation
        // companions are not used by any pass and stay off.
        outExtraFeatures.multiview = deviceMultiviewFeatures.multiview;
        outExtraFeatures.maxMultiviewViewCount = 0u;
        // The query filled the struct's one bit; left set, the chain ENABLES it.
        outExtraFeatures.timelineSemaphore = bWantTimeline ? timelineFeatures.timelineSemaphore : VK_FALSE;
        timelineFeatures.timelineSemaphore = outExtraFeatures.timelineSemaphore;
        LogManager::getSingleton().logMessage(
            String( "Vulkan: timeline semaphores " ) +
            ( outExtraFeatures.timelineSemaphore ? "ENABLED (Vulkan 1.2 core)" : "not available" ) );
        if( outExtraFeatures.multiview )
        {
            PFN_vkGetPhysicalDeviceProperties2KHR GetPhysicalDeviceProperties2KHR =
                (PFN_vkGetPhysicalDeviceProperties2KHR)vkGetInstanceProcAddr(
                    instance, "vkGetPhysicalDeviceProperties2KHR" );
            if( GetPhysicalDeviceProperties2KHR )
            {
                VkPhysicalDeviceMultiviewProperties multiviewProps;
                makeVkStruct( multiviewProps, VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MULTIVIEW_PROPERTIES );
                VkPhysicalDeviceProperties2 props2;
                makeVkStruct( props2, VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2 );
                props2.pNext = &multiviewProps;
                GetPhysicalDeviceProperties2KHR( physicalDevice, &props2 );
                outExtraFeatures.maxMultiviewViewCount = multiviewProps.maxMultiviewViewCount;
            }
            // No count, no multiview: a view mask needs a known ceiling.
            if( !outExtraFeatures.maxMultiviewViewCount )
                outExtraFeatures.multiview = VK_FALSE;
        }
        deviceMultiviewFeatures.multiview = outExtraFeatures.multiview;
        deviceMultiviewFeatures.multiviewGeometryShader = VK_FALSE;
        deviceMultiviewFeatures.multiviewTessellationShader = VK_FALSE;

        // Jahshaka (fork d014b064f (was 0038)): the query above FILLED these structs with
        // everything the driver can do, and this same chain is handed straight to
        // vkCreateDevice - so anything left set here is ENABLED. Keep exactly the
        // bits the engine uses and clear the rest, so enabling the tier cannot
        // quietly change driver behaviour for the rest of the engine.
        // Jahshaka (PHOTON-S1 a): the driver's report of the descriptor-indexing struct is
        // kept before the clear (the engine prints it and refuses a device that lacks a bit
        // it needs: RayPredicate.h, "descriptor-indexing").
        rayQueryFeatures.descriptorIndexingReported = rayQueryFeatures.descriptorIndexing;
        rayQueryFeatures.descriptorIndexingReported.pNext = 0;
        const bool bHasBufferDeviceAddress =
            bWantBufferDeviceAddress && rayQueryFeatures.bufferDeviceAddress.bufferDeviceAddress;
        rayQueryFeatures.enabled = bWantRayQuery && bHasBufferDeviceAddress &&
                                   rayQueryFeatures.accelStruct.accelerationStructure &&
                                   rayQueryFeatures.rayQuery.rayQuery;
        rayQueryFeatures.bufferDeviceAddressEnabled = bHasBufferDeviceAddress;
        {
            // Clear every reported bit, then put back only the ones we use. sType and
            // pNext are restored so the chain vkCreateDevice is about to walk survives.
            auto clearBody = []( auto &featureStruct ) {
                const VkStructureType sType = featureStruct.sType;
                void *const pNext = featureStruct.pNext;
                memset( &featureStruct, 0, sizeof( featureStruct ) );
                featureStruct.sType = sType;
                featureStruct.pNext = pNext;
            };
            clearBody( rayQueryFeatures.accelStruct );
            clearBody( rayQueryFeatures.rayQuery );
            clearBody( rayQueryFeatures.bufferDeviceAddress );
            clearBody( rayQueryFeatures.descriptorIndexing );
            if( rayQueryFeatures.enabled )
            {
                rayQueryFeatures.accelStruct.accelerationStructure = VK_TRUE;
                rayQueryFeatures.rayQuery.rayQuery = VK_TRUE;
            }
            // PUT THE ADDRESS BIT BACK ON ITS OWN QUESTION. It used to sit inside the
            // ray-query arm above, which meant a device without ray query but addresses
            // AVAILABLE was created with the feature DISABLED while
            // hasBufferDeviceAddress() answered true - so the pools got
            // VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT and
            // VK_MEMORY_ALLOCATE_DEVICE_ADDRESS_BIT, vkGetBufferDeviceAddress was
            // called, and a compute shader declared PhysicalStorageBufferAddresses, all
            // four against a feature that was never enabled (VUID-VkBufferCreateInfo-
            // usage-08099, -VkMemoryAllocateInfo-flags-03331, -VkBufferDeviceAddressInfo-
            // buffer-02601 and the SPIR-V capability rule). NVIDIA tolerates every one of
            // them silently, which is exactly why it has to be right here.
            if( bHasBufferDeviceAddress )
                rayQueryFeatures.bufferDeviceAddress.bufferDeviceAddress = VK_TRUE;
            // Jahshaka (PHOTON-S1 a): DESCRIPTOR INDEXING ON - the four bits a bindless read
            // of texture arrays needs (one unsized, partially bound, variable-count binding of
            // sampled images, indexed by nonuniformEXT), each only if the driver reported it.
            // The struct is chained with the ray-query set (VK_KHR_acceleration_structure
            // requires descriptorIndexing, and with it the first three bits: vk.xml's
            // requirements, the spec's "Feature Requirements"); the variable count is not
            // required by the spec. Update-after-bind stays OFF.
            {
                const VkPhysicalDeviceDescriptorIndexingFeatures &reported =
                    rayQueryFeatures.descriptorIndexingReported;
                VkPhysicalDeviceDescriptorIndexingFeatures &enable =
                    rayQueryFeatures.descriptorIndexing;
                enable.runtimeDescriptorArray = reported.runtimeDescriptorArray;
                enable.shaderSampledImageArrayNonUniformIndexing =
                    reported.shaderSampledImageArrayNonUniformIndexing;
                enable.descriptorBindingPartiallyBound = reported.descriptorBindingPartiallyBound;
                enable.descriptorBindingVariableDescriptorCount =
                    reported.descriptorBindingVariableDescriptorCount;
                LogManager::getSingleton().logMessage(
                    String( "Vulkan: descriptor indexing enabled: runtimeDescriptorArray " ) +
                    ( enable.runtimeDescriptorArray ? "1" : "0" ) +
                    ", shaderSampledImageArrayNonUniformIndexing " +
                    ( enable.shaderSampledImageArrayNonUniformIndexing ? "1" : "0" ) +
                    ", descriptorBindingPartiallyBound " +
                    ( enable.descriptorBindingPartiallyBound ? "1" : "0" ) +
                    ", descriptorBindingVariableDescriptorCount " +
                    ( enable.descriptorBindingVariableDescriptorCount ? "1" : "0" ) );
            }
            LogManager::getSingleton().logMessage(
                String( "Vulkan: hardware ray query " ) +
                ( rayQueryFeatures.enabled
                      ? "AVAILABLE (VK_KHR_acceleration_structure + VK_KHR_ray_query enabled)"
                      : "not available" ) );
            LogManager::getSingleton().logMessage(
                String( "Vulkan: buffer device addresses " ) +
                ( bHasBufferDeviceAddress ? "ENABLED (VK_KHR_buffer_device_address)"
                                          : "not available" ) );
        }
        return true;
    }
    //-------------------------------------------------------------------------
    bool VulkanDevice::fillDeviceFeatures2(
        VkPhysicalDeviceFeatures2 &deviceFeatures2,
        VkPhysicalDevice16BitStorageFeatures &device16BitStorageFeatures,
        VkPhysicalDeviceShaderFloat16Int8Features &deviceShaderFloat16Int8Features,
        VkPhysicalDevicePipelineCreationCacheControlFeaturesEXT &deviceCacheControlFeatures,
        VkPhysicalDeviceMultiviewFeatures &deviceMultiviewFeatures )
    {
        // Jahshaka (fork d014b064f+1bccc3f93 (was 0068)): the chain is built by the shared builder above.
        return buildFeatureChain( mInstance->mVkInstance, mPhysicalDevice, mDeviceExtensions,
                                  deviceFeatures2, device16BitStorageFeatures,
                                  deviceShaderFloat16Int8Features, deviceCacheControlFeatures,
                                  deviceMultiviewFeatures, mRayQueryFeatures, mDeviceExtraFeatures,
                                  mInstance->mApiVersion, mTimelineFeatures );
    }
    //-------------------------------------------------------------------------
    void VulkanDevice::destroyQueues( FastArray<VulkanQueue> &queueArray )
    {
        FastArray<VulkanQueue>::iterator itor = queueArray.begin();
        FastArray<VulkanQueue>::iterator endt = queueArray.end();

        while( itor != endt )
        {
            itor->destroy();
            ++itor;
        }
        queueArray.clear();
    }
    //-------------------------------------------------------------------------
    void VulkanDevice::setPhysicalDevice( const std::shared_ptr<VulkanInstance> &instance,
                                          const VulkanPhysicalDevice &physicalDevice,
                                          const VulkanExternalDevice *externalDevice )
    {
        destroy();

        mDeviceLostReason = VK_SUCCESS;

        if( externalDevice )
        {
            LogManager::getSingleton().logMessage(
                "Vulkan: Creating Vulkan Device from External VkVulkan handle" );
        }
        else
        {
            LogManager::getSingleton().logMessage( "Vulkan: Selected \"" + physicalDevice.title +
                                                   "\" physical device" );
        }

        mIsExternal = externalDevice != nullptr;

        // update physical device properties
        if( mInstance != instance || mPhysicalDevice != physicalDevice.physicalDevice )
        {
            mInstance = instance;
            mPhysicalDevice = physicalDevice.physicalDevice;

            memset( &mDeviceMemoryProperties, 0, sizeof( mDeviceMemoryProperties ) );
            vkGetPhysicalDeviceMemoryProperties( mPhysicalDevice, &mDeviceMemoryProperties );

            // mDeviceExtraFeatures gets initialized later, once we analyzed all device extensions
            memset( &mDeviceExtraFeatures, 0, sizeof( mDeviceExtraFeatures ) );

            // Query all available and selectively enable required features
            fillDeviceFeatures();

            mSupportedStages = 0xFFFFFFFF;
            if( !mDeviceFeatures.geometryShader )
                mSupportedStages ^= VK_PIPELINE_STAGE_GEOMETRY_SHADER_BIT;
            if( !mDeviceFeatures.tessellationShader )
            {
                mSupportedStages ^= VK_PIPELINE_STAGE_TESSELLATION_CONTROL_SHADER_BIT |
                                    VK_PIPELINE_STAGE_TESSELLATION_EVALUATION_SHADER_BIT;
            }

            uint32 numQueues;
            vkGetPhysicalDeviceQueueFamilyProperties( mPhysicalDevice, &numQueues, NULL );
            if( numQueues == 0u )
            {
                OGRE_EXCEPT( Exception::ERR_RENDERINGAPI_ERROR, "Vulkan device is reporting 0 queues!",
                             "VulkanDevice::createDevice" );
            }
            mQueueProps.resize( numQueues );
            vkGetPhysicalDeviceQueueFamilyProperties( mPhysicalDevice, &numQueues, &mQueueProps[0] );
        }

        // Obtain logical device
        uint32 numExtensions = 0;
        VkResult result = vkEnumerateDeviceExtensionProperties( mPhysicalDevice, 0, &numExtensions, 0 );
        checkVkResult( this, result, "vkEnumerateDeviceExtensionProperties" );

        FastArray<VkExtensionProperties> availableExtensions;
        availableExtensions.resize( numExtensions );
        result = vkEnumerateDeviceExtensionProperties( mPhysicalDevice, 0, &numExtensions,
                                                       availableExtensions.begin() );
        checkVkResult( this, result, "vkEnumerateDeviceExtensionProperties" );

        if( !externalDevice )
        {
            // Jahshaka (ENGINE-UPGRADE-ASYNC): ONE compute queue, for the async compute
            // Component (findComputeQueue: a compute-only family first). Upstream asks none.
            createDevice( availableExtensions, jahAsyncComputeRequested() ? 1u : 0u, 0u );
        }
        else
        {
            mDevice = externalDevice->device;

            mPresentQueue = externalDevice->presentQueue;
            mGraphicsQueue.setExternalQueue( this, VulkanQueue::Graphics,
                                             externalDevice->graphicsQueue );

            // Filter wrongly-provided extensions
            //
            // Jahshaka (fork d014b064f+1bccc3f93 (was 0068)): the per-extension "Found device extension"
            // line is NOT repeated here. On the OpenXR route the caller has already
            // enumerated and logged the very same list to build the creation request,
            // so this loop printed every name on this device a second time.
            std::set<String> extensions;
            for( auto &ext : availableExtensions )
                extensions.insert( ext.extensionName );
            auto extFilter = [&extensions]( const VkExtensionProperties &elem ) {
                if( extensions.find( elem.extensionName ) != extensions.end() )
                    return false;
                LogManager::getSingleton().logMessage(
                    "Vulkan: [INFO] External Device claims extension " + String( elem.extensionName ) +
                    " is present but it's not. This is normal. Ignoring." );
                return true;
            };
            FastArray<VkExtensionProperties> edx = externalDevice->deviceExtensions;
            edx.resize( size_t( std::remove_if( edx.begin(), edx.end(), extFilter ) - edx.begin() ) );

            mDeviceExtensions.reserve( edx.size() );
            for( auto &ext : edx )
            {
                LogManager::getSingleton().logMessage(
                    "Vulkan: Externally requested Device Extension: " + String( ext.extensionName ) );
                mDeviceExtensions.push_back( ext.extensionName );
            }
            std::sort( mDeviceExtensions.begin(), mDeviceExtensions.end() );
            mJahCreationFeedback = hasDeviceExtension( VK_EXT_PIPELINE_CREATION_FEEDBACK_EXTENSION_NAME );

            // Initialize mDeviceExtraFeatures
            VkPhysicalDeviceFeatures2 deviceFeatures2;
            VkPhysicalDevice16BitStorageFeatures device16BitStorageFeatures;
            VkPhysicalDeviceShaderFloat16Int8Features deviceShaderFloat16Int8Features;
            VkPhysicalDevicePipelineCreationCacheControlFeaturesEXT deviceCacheControlFeatures;
            VkPhysicalDeviceMultiviewFeatures deviceMultiviewFeatures;
            fillDeviceFeatures2( deviceFeatures2, device16BitStorageFeatures,
                                 deviceShaderFloat16Int8Features, deviceCacheControlFeatures,
                                 deviceMultiviewFeatures );
        }

        vkGetPhysicalDeviceProperties( mPhysicalDevice, &mDeviceProperties );

        initQueues();

#ifdef OGRE_VK_WORKAROUND_BROKEN_VKPIPELINECACHE
        if( mDeviceProperties.vendorID == 0x1010 )
        {
            // GPU_IMGTEC / PowerVR.
            // Just assume they are all broken until we have more info.
            Workarounds::mBrokenVkPipelineCache = true;
            // For what is worth (also it's more likely to be driver version dependant than device ID):
            // PowerVR Rogue GE8100
            // 0x22021016u,
            // PowerVR Rogue GE8300
            // 0x22054030u,
            // PowerVR Rogue GE8300
            // 0x22054038u,
            // PowerVR Rogue GE8320
            // 0x22104018u,
            // PowerVR Rogue GE8322
            // 0x22104218u,
            // PowerVR Rogue GM9446
            // 0x24208504u
            // This is further more mysterious: LENOVO Lenovo TB-X6C6X (GE8320):
            // https://vulkan.gpuinfo.org/displayreport.php?id=19080
            // Samsung SM-A045M (GE8320):
            // https://vulkan.gpuinfo.org/displayreport.php?id=30570#properties
            //
            // Are extremely similar, notably different on:
            //  1. Android version (12 vs 14).
            //  2. The last 5 bytes of pipelineCacheUUID.
            //  3. A045M has VK_EXT_swapchain_maintenance1 extension.
            //  4. Available VRAM.
            //
            // The Lenovo one is broken, Samsung one is fine.
        }
#endif

#ifdef OGRE_VK_WORKAROUND_BROKEN_VKPIPELINECACHE
        if( !Workarounds::mBrokenVkPipelineCache )
#endif
        {
            // initial pipeline cache
            VkPipelineCacheCreateInfo pipelineCacheCreateInfo;
            makeVkStruct( pipelineCacheCreateInfo, VK_STRUCTURE_TYPE_PIPELINE_CACHE_CREATE_INFO );
            // (Jahshaka, FRAME-MONITOR-DOOR-1) FLAGS 0 — NEVER EXTERNALLY SYNCHRONIZED, and the documented thread-safety
            // of savePipelineCache rests on it: the host's disk-cache writer reads this cache while the render thread
            // and the compile workers create pipelines with it, legal because vkGetPipelineCacheData's pipelineCache
            // carries no externsync in vk.xml and vkCreate*Pipelines' is externsync only for a cache created with
            // VK_PIPELINE_CACHE_CREATE_EXTERNALLY_SYNCHRONIZED_BIT. Keep the flags 0.
            result =
                vkCreatePipelineCache( mDevice, &pipelineCacheCreateInfo, nullptr, &mPipelineCache );
            checkVkResult( this, result, "vkCreatePipelineCache" );
        }

        // debug utils
        initUtils( mDevice );
    }
    //-------------------------------------------------------------------------
    void VulkanDevice::findGraphicsQueue( FastArray<uint32> &inOutUsedQueueCount )
    {
        const size_t numQueues = mQueueProps.size();
        for( size_t i = 0u; i < numQueues; ++i )
        {
            if( mQueueProps[i].queueFlags & VK_QUEUE_GRAPHICS_BIT &&
                inOutUsedQueueCount[i] < mQueueProps[i].queueCount )
            {
                mGraphicsQueue.setQueueData( this, VulkanQueue::Graphics, static_cast<uint32>( i ),
                                             inOutUsedQueueCount[i] );
                ++inOutUsedQueueCount[i];
                return;
            }
        }

        OGRE_EXCEPT( Exception::ERR_RENDERINGAPI_ERROR,
                     "GPU does not expose Graphics queue. Cannot be used for rendering",
                     "VulkanQueue::findGraphicsQueue" );
    }
    //-------------------------------------------------------------------------
    void VulkanDevice::findComputeQueue( FastArray<uint32> &inOutUsedQueueCount, uint32 maxNumQueues )
    {
        // Jahshaka (ENGINE-UPGRADE-ASYNC): THE FAMILY PREFERENCE. Pass 0 takes a compute-only
        // family (COMPUTE without GRAPHICS: the hardware's async compute engine); pass 1 a
        // further queue of any compute family (the graphics family's second queue). Upstream
        // took the first compute family with a free slot -- on NVIDIA queue 1 of the graphics
        // family 0. Every queue made here is the async compute Component's own-slot queue.
        const size_t numQueues = mQueueProps.size();
        for( int pass = 0; pass < 2; ++pass )
        {
            for( size_t i = 0u; i < numQueues && mComputeQueues.size() < maxNumQueues; ++i )
            {
                const VkQueueFlags flags = mQueueProps[i].queueFlags;
                if( !( flags & VK_QUEUE_COMPUTE_BIT ) ||
                    inOutUsedQueueCount[i] >= mQueueProps[i].queueCount )
                    continue;
                if( pass == 0 && ( flags & VK_QUEUE_GRAPHICS_BIT ) )
                    continue;
                mComputeQueues.push_back( VulkanQueue() );
                mComputeQueues.back().setQueueData( this, VulkanQueue::Compute, static_cast<uint32>( i ),
                                                    inOutUsedQueueCount[i] );
                mComputeQueues.back()._jahSetOwnSlots( true );
                ++inOutUsedQueueCount[i];
            }
        }
    }
    //-------------------------------------------------------------------------
    bool VulkanDevice::jahAsyncComputeRequested()
    {
        static const bool requested = []()
        {
            const char *v = getenv( "JAH_VK_ASYNC_COMPUTE" );
            return !( v && strcmp( v, "0" ) == 0 );
        }();
        return requested;
    }
    //-------------------------------------------------------------------------
    void VulkanDevice::findTransferQueue( FastArray<uint32> &inOutUsedQueueCount, uint32 maxNumQueues )
    {
        const size_t numQueues = mQueueProps.size();
        for( size_t i = 0u; i < numQueues && mTransferQueues.size() < maxNumQueues; ++i )
        {
            if( mQueueProps[i].queueFlags & VK_QUEUE_TRANSFER_BIT &&
                !( mQueueProps[i].queueFlags & ( VK_QUEUE_GRAPHICS_BIT | VK_QUEUE_COMPUTE_BIT ) ) &&
                inOutUsedQueueCount[i] < mQueueProps[i].queueCount )
            {
                mTransferQueues.push_back( VulkanQueue() );
                mTransferQueues.back().setQueueData( this, VulkanQueue::Transfer,
                                                     static_cast<uint32>( i ), inOutUsedQueueCount[i] );
                ++inOutUsedQueueCount[i];
            }
        }
    }
    //-------------------------------------------------------------------------
    void VulkanDevice::fillQueueCreationInfo( uint32 maxComputeQueues, uint32 maxTransferQueues,
                                              FastArray<VkDeviceQueueCreateInfo> &outQueueCiArray )
    {
        const size_t numQueueFamilies = mQueueProps.size();

        FastArray<uint32> usedQueueCount;
        usedQueueCount.resize( numQueueFamilies, 0u );

        // Jahshaka (ENGINE-UPGRADE-ASYNC): every family, once per device creation.
        for( size_t i = 0u; i < numQueueFamilies; ++i )
        {
            const VkQueueFlags f = mQueueProps[i].queueFlags;
            String flags;
            if( f & VK_QUEUE_GRAPHICS_BIT ) flags += "G";
            if( f & VK_QUEUE_COMPUTE_BIT ) flags += "C";
            if( f & VK_QUEUE_TRANSFER_BIT ) flags += "T";
            if( f & VK_QUEUE_SPARSE_BINDING_BIT ) flags += "S";
            if( f & ~VkQueueFlags( VK_QUEUE_GRAPHICS_BIT | VK_QUEUE_COMPUTE_BIT |
                                   VK_QUEUE_TRANSFER_BIT | VK_QUEUE_SPARSE_BINDING_BIT ) )
                flags += "+other";
            LogManager::getSingleton().logMessage(
                "Vulkan: queue family " + StringConverter::toString( i ) + ": flags " + flags +
                " count " + StringConverter::toString( mQueueProps[i].queueCount ) +
                " timestampValidBits " + StringConverter::toString( mQueueProps[i].timestampValidBits ) );
        }
        if( !jahAsyncComputeRequested() )
            LogManager::getSingleton().logMessage( "Vulkan: JAH_VK_ASYNC_COMPUTE=0: no compute queue requested" );

        findGraphicsQueue( usedQueueCount );
        findComputeQueue( usedQueueCount, maxComputeQueues );
        findTransferQueue( usedQueueCount, maxTransferQueues );

        VkDeviceQueueCreateInfo queueCi;
        makeVkStruct( queueCi, VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO );

        for( size_t i = 0u; i < numQueueFamilies; ++i )
        {
            queueCi.queueFamilyIndex = static_cast<uint32>( i );
            queueCi.queueCount = usedQueueCount[i];
            if( queueCi.queueCount > 0u )
                outQueueCiArray.push_back( queueCi );
        }
    }
    //-------------------------------------------------------------------------
    void VulkanDevice::fillDeviceExtensionRequest(
        VkPhysicalDevice physicalDevice, const FastArray<VkExtensionProperties> &availableExtensions,
        FastArray<const char *> &outExtensions )
    {
        // Jahshaka (fork d014b064f+1bccc3f93 (was 0068)): lifted out of createDevice(), its one caller
        // (the external-creator exporter it once also served was deleted by VR-START-1).
        outExtensions.clear();
        for( const VkExtensionProperties &ext : availableExtensions )
        {
            const String extensionName = ext.extensionName;
            LogManager::getSingleton().logMessage( "Vulkan: Found device extension: " + extensionName );

            if( extensionName == VK_KHR_MAINTENANCE2_EXTENSION_NAME )
                outExtensions.push_back( VK_KHR_MAINTENANCE2_EXTENSION_NAME );
            else if( extensionName == VK_EXT_PIPELINE_CREATION_CACHE_CONTROL_EXTENSION_NAME )
                outExtensions.push_back( VK_EXT_PIPELINE_CREATION_CACHE_CONTROL_EXTENSION_NAME );
            // Jahshaka (SHADER-SYSTEM-1 stage 8): every pipeline create says what the driver did (the compile report)
            else if( extensionName == VK_EXT_PIPELINE_CREATION_FEEDBACK_EXTENSION_NAME )
                outExtensions.push_back( VK_EXT_PIPELINE_CREATION_FEEDBACK_EXTENSION_NAME );
            else if( extensionName == VK_EXT_SHADER_SUBGROUP_VOTE_EXTENSION_NAME )
                outExtensions.push_back( VK_EXT_SHADER_SUBGROUP_VOTE_EXTENSION_NAME );
            else if( extensionName == VK_EXT_SHADER_VIEWPORT_INDEX_LAYER_EXTENSION_NAME )
                outExtensions.push_back( VK_EXT_SHADER_VIEWPORT_INDEX_LAYER_EXTENSION_NAME );
            else if( extensionName == VK_KHR_MULTIVIEW_EXTENSION_NAME )
                outExtensions.push_back( VK_KHR_MULTIVIEW_EXTENSION_NAME );
            else if( extensionName == VK_KHR_STORAGE_BUFFER_STORAGE_CLASS_EXTENSION_NAME )
            {
                // Required by VK_KHR_16bit_storage
                outExtensions.push_back( VK_KHR_STORAGE_BUFFER_STORAGE_CLASS_EXTENSION_NAME );
            }
            else if( extensionName == VK_KHR_16BIT_STORAGE_EXTENSION_NAME )
                outExtensions.push_back( VK_KHR_16BIT_STORAGE_EXTENSION_NAME );
            else if( extensionName == VK_KHR_SHADER_FLOAT16_INT8_EXTENSION_NAME )
                outExtensions.push_back( VK_KHR_SHADER_FLOAT16_INT8_EXTENSION_NAME );
            else if( extensionName == VK_AMD_SHADER_TRINARY_MINMAX_EXTENSION_NAME )
                outExtensions.push_back( VK_AMD_SHADER_TRINARY_MINMAX_EXTENSION_NAME );
            // Portability drivers (MoltenVK): the spec REQUIRES enabling this
            // extension when the physical device advertises it
            // (VUID-VkDeviceCreateInfo-pProperties-04451). String literal on
            // purpose: the name macro lives behind VK_ENABLE_BETA_EXTENSIONS.
            else if( extensionName == "VK_KHR_portability_subset" )
                outExtensions.push_back( "VK_KHR_portability_subset" );
            // Jahshaka (fork d014b064f (was 0038)): the hardware ray-query set. Every one of
            // these is requested ONLY if the driver advertises it, exactly like the
            // names above; on a device without them nothing changes. Ogre itself uses
            // none of them - they exist so a Jahshaka-owned compute pass can build
            // acceleration structures and run inline ray queries.
            // Each arm pushes the MACRO, which is a string literal with static
            // storage - never extensionName.c_str(), which dies with this loop
            // iteration while the list keeps the pointer.
            else if( extensionName == VK_KHR_ACCELERATION_STRUCTURE_EXTENSION_NAME )
                outExtensions.push_back( VK_KHR_ACCELERATION_STRUCTURE_EXTENSION_NAME );
            else if( extensionName == VK_KHR_RAY_QUERY_EXTENSION_NAME )
                outExtensions.push_back( VK_KHR_RAY_QUERY_EXTENSION_NAME );
            // Jahshaka (THE GPU CHECKPOINTS): requested only when the host asks
            // (msDiagnosticCheckpointsAllowed) and the driver advertises it.
            else if( msDiagnosticCheckpointsAllowed &&
                     extensionName == VK_NV_DEVICE_DIAGNOSTIC_CHECKPOINTS_EXTENSION_NAME )
                outExtensions.push_back( VK_NV_DEVICE_DIAGNOSTIC_CHECKPOINTS_EXTENSION_NAME );
            // Jahshaka (THE DEVICE FAULT REPORT): requested only when the host asks (msDeviceFaultAllowed) and the
            // driver advertises them; the binding report also needs the instance's VK_EXT_debug_utils.
            else if( msDeviceFaultAllowed && extensionName == VK_EXT_DEVICE_FAULT_EXTENSION_NAME )
                outExtensions.push_back( VK_EXT_DEVICE_FAULT_EXTENSION_NAME );
            else if( msDeviceFaultAllowed && extensionName == VK_NV_DEVICE_DIAGNOSTICS_CONFIG_EXTENSION_NAME )
                outExtensions.push_back( VK_NV_DEVICE_DIAGNOSTICS_CONFIG_EXTENSION_NAME );
            else if( msDeviceFaultAllowed && VulkanInstance::hasExtension( VK_EXT_DEBUG_UTILS_EXTENSION_NAME ) &&
                     extensionName == VK_EXT_DEVICE_ADDRESS_BINDING_REPORT_EXTENSION_NAME )
                outExtensions.push_back( VK_EXT_DEVICE_ADDRESS_BINDING_REPORT_EXTENSION_NAME );
            else if( extensionName == VK_KHR_DEFERRED_HOST_OPERATIONS_EXTENSION_NAME )
                outExtensions.push_back( VK_KHR_DEFERRED_HOST_OPERATIONS_EXTENSION_NAME );
            // Jahshaka: buffer device addresses are NOT part of the ray set - see
            // RayQueryVkFeatures::bufferDeviceAddress. Requested whenever the driver
            // advertises them, rays or no rays.
            else if( extensionName == VK_KHR_BUFFER_DEVICE_ADDRESS_EXTENSION_NAME )
                outExtensions.push_back( VK_KHR_BUFFER_DEVICE_ADDRESS_EXTENSION_NAME );
            else if( extensionName == VK_EXT_DESCRIPTOR_INDEXING_EXTENSION_NAME )
                outExtensions.push_back( VK_EXT_DESCRIPTOR_INDEXING_EXTENSION_NAME );
            else if( extensionName == VK_KHR_SPIRV_1_4_EXTENSION_NAME )
                outExtensions.push_back( VK_KHR_SPIRV_1_4_EXTENSION_NAME );
            else if( extensionName == VK_KHR_SHADER_FLOAT_CONTROLS_EXTENSION_NAME )
                outExtensions.push_back( VK_KHR_SHADER_FLOAT_CONTROLS_EXTENSION_NAME );
            // Jahshaka (ATOM S3-DRAW, N-1): vkCmdDrawIndexedIndirectCountKHR, so the
            // visibility buffer's id pass draws exactly the cull's survivors with the
            // count the GPU wrote, never a capacity's worth of stale commands. The
            // extension has no feature struct: enabling it is the whole request.
            // Ogre itself never calls it; hasDeviceExtension() says whether it is on.
            else if( extensionName == VK_KHR_DRAW_INDIRECT_COUNT_EXTENSION_NAME )
                outExtensions.push_back( VK_KHR_DRAW_INDIRECT_COUNT_EXTENSION_NAME );
        }

        outExtensions.push_back( VK_KHR_SWAPCHAIN_EXTENSION_NAME );

        // Jahshaka fork d014b064f+1a64cd1d8 (was 0013): fifo_latest_ready = vsync without the FIFO
        // queue backlog (NVIDIA xcb has no MAILBOX). A separate pass on
        // purpose - this block must stay clear of fork d014b064f (was 0006)'s context.
        // String literals like portability_subset: the name macros need a
        // recent SDK and the KHR/EXT spellings alias the same enum value.
        for( const VkExtensionProperties &ext : availableExtensions )
        {
            const String extensionName = ext.extensionName;
            if( extensionName == "VK_KHR_present_mode_fifo_latest_ready" )
                outExtensions.push_back( "VK_KHR_present_mode_fifo_latest_ready" );
            else if( extensionName == "VK_EXT_present_mode_fifo_latest_ready" )
                outExtensions.push_back( "VK_EXT_present_mode_fifo_latest_ready" );
        }

        // Jahshaka (VR-START-1): THE OPENXR INTEROP SET, device half - what
        // XR_KHR_vulkan_enable's xrGetVulkanDeviceExtensionsKHR asks of the application
        // (Monado 25 and WiVRn 26 both list exactly these nine). Most are core in 1.1/1.2
        // and change nothing; the three _fd ones let the runtime share swapchain memory
        // and semaphores with us. Enabled whenever the driver advertises them, on every
        // device, so an XrSession can be bound to the engine's OWN device after a
        // desktop boot (and again after a headset reconnect) instead of the runtime
        // having to create the device at boot. A separate pass, like the one above.
        {
            static const char *const kXrInterop[] = {
                VK_KHR_DEDICATED_ALLOCATION_EXTENSION_NAME,
                VK_KHR_EXTERNAL_FENCE_EXTENSION_NAME,
                VK_KHR_EXTERNAL_MEMORY_EXTENSION_NAME,
                VK_KHR_EXTERNAL_SEMAPHORE_EXTENSION_NAME,
                VK_KHR_GET_MEMORY_REQUIREMENTS_2_EXTENSION_NAME,
                VK_KHR_IMAGE_FORMAT_LIST_EXTENSION_NAME,
#if !defined( _WIN32 ) && !defined( __APPLE__ )
                VK_KHR_EXTERNAL_MEMORY_FD_EXTENSION_NAME,
                VK_KHR_EXTERNAL_SEMAPHORE_FD_EXTENSION_NAME,
                VK_KHR_EXTERNAL_FENCE_FD_EXTENSION_NAME,
#endif
            };
            for( const char *want : kXrInterop )
            {
                bool advertised = false, already = false;
                for( const VkExtensionProperties &ext : availableExtensions )
                    advertised = advertised || strcmp( ext.extensionName, want ) == 0;
                for( const char *have : outExtensions )
                    already = already || strcmp( have, want ) == 0;
                if( advertised && !already )
                    outExtensions.push_back( want );
            }
        }

#if OGRE_DEBUG_MODE >= OGRE_DEBUG_HIGH
        if( VulkanInstance::hasValidationLayers )
            outExtensions.push_back( VK_EXT_DEBUG_MARKER_EXTENSION_NAME );
#endif

#ifdef OGRE_VULKAN_USE_SWAPPY
        // Add any extensions that SwappyVk requires:
        uint32_t numSwappyRequiredExtensions = 0u;
        SwappyVk_determineDeviceExtensions(
            physicalDevice, static_cast<uint32_t>( availableExtensions.size() ),
            const_cast<VkExtensionProperties *>( availableExtensions.begin() ),  // swappy API flaw
            &numSwappyRequiredExtensions, 0 );

        struct ExtName
        {
            char name[VK_MAX_EXTENSION_NAME_SIZE];
        };
        FastArray<ExtName> swappyRequiredExtensionNames;
        swappyRequiredExtensionNames.resize( numSwappyRequiredExtensions );

        FastArray<char *> swappyRequiredExtensionNamesTmp;
        swappyRequiredExtensionNamesTmp.reserve( numSwappyRequiredExtensions );
        for( ExtName &extName : swappyRequiredExtensionNames )
            swappyRequiredExtensionNamesTmp.push_back( extName.name );

        SwappyVk_determineDeviceExtensions(
            physicalDevice, static_cast<uint32_t>( availableExtensions.size() ),
            const_cast<VkExtensionProperties *>( availableExtensions.begin() ),  // swappy API flaw
            &numSwappyRequiredExtensions, swappyRequiredExtensionNamesTmp.begin() );

        for( const char *swappyReqExtension : swappyRequiredExtensionNamesTmp )
        {
            bool bAlreadyAdded = false;
            for( const char *alreadyAdded : outExtensions )
            {
                if( strncmp( alreadyAdded, swappyReqExtension, VK_MAX_EXTENSION_NAME_SIZE ) == 0 )
                {
                    bAlreadyAdded = true;
                    break;
                }
            }
            if( !bAlreadyAdded )
                outExtensions.push_back( swappyReqExtension );
        }
#endif

    }
    //-------------------------------------------------------------------------
    void VulkanDevice::createDevice( const FastArray<VkExtensionProperties> &availableExtensions,
                                     uint32 maxComputeQueues, uint32 maxTransferQueues )
    {
        // Jahshaka (fork d014b064f+1bccc3f93 (was 0068)): the list itself lives in fillDeviceExtensionRequest().
        FastArray<const char *> deviceExtensions;
        fillDeviceExtensionRequest( mPhysicalDevice, availableExtensions, deviceExtensions );

        mDeviceExtensions.clear();
        mDeviceExtensions.reserve( deviceExtensions.size() );
        for( auto ext : deviceExtensions )
        {
            LogManager::getSingleton().logMessage( "Vulkan: Requesting device extension: " +
                                                   String( ext ) );
            mDeviceExtensions.push_back( ext );
        }
        std::sort( mDeviceExtensions.begin(), mDeviceExtensions.end() );
        mJahCreationFeedback = hasDeviceExtension( VK_EXT_PIPELINE_CREATION_FEEDBACK_EXTENSION_NAME );

        // Setup queue creation
        FastArray<VkDeviceQueueCreateInfo> queueCreateInfo;
        fillQueueCreationInfo( maxComputeQueues, maxTransferQueues, queueCreateInfo );

        FastArray<FastArray<float> > queuePriorities;
        queuePriorities.resize( queueCreateInfo.size() );

        for( size_t i = 0u; i < queueCreateInfo.size(); ++i )
        {
            queuePriorities[i].resize( queueCreateInfo[i].queueCount, 1.0f );
            queueCreateInfo[i].pQueuePriorities = queuePriorities[i].begin();
        }

        VkDeviceCreateInfo createInfo;
        makeVkStruct( createInfo, VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO );

        createInfo.enabledExtensionCount = static_cast<uint32>( deviceExtensions.size() );
        createInfo.ppEnabledExtensionNames = deviceExtensions.begin();

        createInfo.queueCreateInfoCount = static_cast<uint32>( queueCreateInfo.size() );
        createInfo.pQueueCreateInfos = &queueCreateInfo[0];

        VkPhysicalDeviceFeatures2 deviceFeatures2;
        VkPhysicalDevice16BitStorageFeatures device16BitStorageFeatures;
        VkPhysicalDeviceShaderFloat16Int8Features deviceShaderFloat16Int8Features;
        VkPhysicalDevicePipelineCreationCacheControlFeaturesEXT deviceCacheControlFeatures;
        VkPhysicalDeviceMultiviewFeatures deviceMultiviewFeatures;
#ifdef VK_KHR_present_mode_fifo_latest_ready
        // Jahshaka fork d014b064f+1a64cd1d8 (was 0013): the present mode is legal only when its feature
        // was enabled at device creation. Guarded on the SDK macro so an older
        // SDK compiles this patch to nothing (and the window side then never
        // selects the mode, because the extension was never requested).
        VkPhysicalDevicePresentModeFifoLatestReadyFeaturesKHR fifoLatestReadyFeature;
        makeVkStruct( fifoLatestReadyFeature,
                      VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PRESENT_MODE_FIFO_LATEST_READY_FEATURES_KHR );
        fifoLatestReadyFeature.presentModeFifoLatestReady = VK_TRUE;
#endif
        if( fillDeviceFeatures2( deviceFeatures2, device16BitStorageFeatures,
                                 deviceShaderFloat16Int8Features, deviceCacheControlFeatures,
                                 deviceMultiviewFeatures ) )
        {
            createInfo.pNext = &deviceFeatures2;
            deviceFeatures2.features = mDeviceFeatures;
#ifdef VK_KHR_present_mode_fifo_latest_ready
            if( hasDeviceExtension( "VK_KHR_present_mode_fifo_latest_ready" ) ||
                hasDeviceExtension( "VK_EXT_present_mode_fifo_latest_ready" ) )
            {
                fifoLatestReadyFeature.pNext = deviceFeatures2.pNext;
                deviceFeatures2.pNext = &fifoLatestReadyFeature;
            }
#endif
        }
        else
            createInfo.pEnabledFeatures = &mDeviceFeatures;

        // Jahshaka (THE DEVICE FAULT REPORT): the two extensions' features, where the device supports them (queried
        // first: enabling an unsupported feature fails the device). Only on the features2 route.
        VkPhysicalDeviceFaultFeaturesEXT jahFaultFeatures;
        VkPhysicalDeviceAddressBindingReportFeaturesEXT jahBindingFeatures;
        makeVkStruct( jahFaultFeatures, VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FAULT_FEATURES_EXT );
        makeVkStruct( jahBindingFeatures, VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ADDRESS_BINDING_REPORT_FEATURES_EXT );
        const bool jahFaultExt = hasDeviceExtension( VK_EXT_DEVICE_FAULT_EXTENSION_NAME );
        const bool jahBindingExt = hasDeviceExtension( VK_EXT_DEVICE_ADDRESS_BINDING_REPORT_EXTENSION_NAME );
        const bool jahDiagExt = hasDeviceExtension( VK_NV_DEVICE_DIAGNOSTICS_CONFIG_EXTENSION_NAME );
        VkPhysicalDeviceDiagnosticsConfigFeaturesNV jahDiagFeatures;
        VkDeviceDiagnosticsConfigCreateInfoNV jahDiagConfig;
        makeVkStruct( jahDiagFeatures, VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DIAGNOSTICS_CONFIG_FEATURES_NV );
        makeVkStruct( jahDiagConfig, VK_STRUCTURE_TYPE_DEVICE_DIAGNOSTICS_CONFIG_CREATE_INFO_NV );
        if( msDeviceFaultAllowed && createInfo.pNext == &deviceFeatures2 && jahDiagExt )
        {
            VkPhysicalDeviceFeatures2 query;
            makeVkStruct( query, VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2 );
            query.pNext = &jahDiagFeatures;
            vkGetPhysicalDeviceFeatures2( mPhysicalDevice, &query );
            mJahDiagnosticsConfig = jahDiagFeatures.diagnosticsConfig == VK_TRUE;
            if( mJahDiagnosticsConfig )
            {
                jahDiagFeatures.pNext = deviceFeatures2.pNext;
                deviceFeatures2.pNext = &jahDiagFeatures;
                jahDiagConfig.flags = VK_DEVICE_DIAGNOSTICS_CONFIG_ENABLE_SHADER_DEBUG_INFO_BIT_NV |
                                      VK_DEVICE_DIAGNOSTICS_CONFIG_ENABLE_RESOURCE_TRACKING_BIT_NV |
                                      VK_DEVICE_DIAGNOSTICS_CONFIG_ENABLE_AUTOMATIC_CHECKPOINTS_BIT_NV |
                                      VK_DEVICE_DIAGNOSTICS_CONFIG_ENABLE_SHADER_ERROR_REPORTING_BIT_NV;
                // (a VkDeviceCreateInfo extension: after the features, ahead of what the chain already holds)
                jahDiagConfig.pNext = deviceFeatures2.pNext;
                deviceFeatures2.pNext = &jahDiagConfig;
            }
        }
        if( msDeviceFaultAllowed && createInfo.pNext == &deviceFeatures2 && ( jahFaultExt || jahBindingExt ) )
        {
            VkPhysicalDeviceFeatures2 query;
            makeVkStruct( query, VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2 );
            jahBindingFeatures.pNext = nullptr;
            jahFaultFeatures.pNext = jahBindingExt ? &jahBindingFeatures : nullptr;
            query.pNext = jahFaultExt ? (void *)&jahFaultFeatures : (void *)&jahBindingFeatures;
            vkGetPhysicalDeviceFeatures2( mPhysicalDevice, &query );
            mJahDeviceFault = jahFaultExt && jahFaultFeatures.deviceFault;
            mJahDeviceFaultVendorBinary = mJahDeviceFault && jahFaultFeatures.deviceFaultVendorBinary;
            mJahAddressBindingReport = jahBindingExt && jahBindingFeatures.reportAddressBinding;
            jahFaultFeatures.deviceFault = mJahDeviceFault ? VK_TRUE : VK_FALSE;
            jahFaultFeatures.deviceFaultVendorBinary = mJahDeviceFaultVendorBinary ? VK_TRUE : VK_FALSE;
            jahBindingFeatures.reportAddressBinding = mJahAddressBindingReport ? VK_TRUE : VK_FALSE;
            if( jahFaultExt )
            {
                jahFaultFeatures.pNext = deviceFeatures2.pNext;
                deviceFeatures2.pNext = &jahFaultFeatures;
            }
            if( jahBindingExt )
            {
                jahBindingFeatures.pNext = deviceFeatures2.pNext;
                deviceFeatures2.pNext = &jahBindingFeatures;
            }
        }

        VkResult result = vkCreateDevice( mPhysicalDevice, &createInfo, NULL, &mDevice );
        checkVkResult( this, result, "vkCreateDevice" );

        // Jahshaka (ENGINE-UPGRADE-ASYNC stage 2): the families a CONCURRENT resource is shared
        // over, known now, before the VaoManager's first pool or any image exists.
        mJahShareFamilyCount = 0u;
        if( !mComputeQueues.empty() && mDeviceExtraFeatures.timelineSemaphore &&
            mComputeQueues[0].mFamilyIdx != mGraphicsQueue.mFamilyIdx )
        {
            mJahShareFamilies[0] = mGraphicsQueue.mFamilyIdx;
            mJahShareFamilies[1] = mComputeQueues[0].mFamilyIdx;
            mJahShareFamilyCount = 2u;
        }
    }
    //-------------------------------------------------------------------------
    bool VulkanDevice::hasDeviceExtension( const IdString extension ) const
    {
        FastArray<IdString>::const_iterator itor =
            std::lower_bound( mDeviceExtensions.begin(), mDeviceExtensions.end(), extension );
        return itor != mDeviceExtensions.end() && *itor == extension;
    }
    //-------------------------------------------------------------------------
    void VulkanDevice::jahFeedbackBegin( JahFeedback &fb, const void *&pNext ) const
    {
        memset( &fb, 0, sizeof( fb ) );
        fb.chained = mJahCreationFeedback;
        if( fb.chained )
        {
            // The whole pipeline's feedback alone: a stage count of 0 is valid (no per-stage array)
            fb.info.sType = VK_STRUCTURE_TYPE_PIPELINE_CREATION_FEEDBACK_CREATE_INFO_EXT;
            fb.info.pNext = pNext;
            fb.info.pPipelineCreationFeedback = &fb.whole;
            pNext = &fb.info;
        }
        fb.startMs = RenderSystem::_jahReportMs();
    }
    //-------------------------------------------------------------------------
    uint8 VulkanDevice::jahResultOf( VkResult r )
    {
        return r == VK_SUCCESS                       ? uint8( RenderSystem::JahMade )
               : r == VK_PIPELINE_COMPILE_REQUIRED_EXT ? uint8( RenderSystem::JahDeferred )
                                                     : uint8( RenderSystem::JahFailed );
    }
    //-------------------------------------------------------------------------
    void VulkanDevice::jahFeedbackNote( const JahFeedback &fb, uint8 kind, const char *name, uint8 resultClass,
                                        uint64 vsKey, uint64 psKey, uint32 aheadId )
    {
        RenderSystem::JahCompileEntry e = RenderSystem::_jahEntry( kind, name, fb.startMs );
        e.hostMs = RenderSystem::_jahReportMs() - fb.startMs;
        e.result = resultClass;
        e.vsKey = vsKey;
        e.psKey = psKey;
        e.aheadId = aheadId;
        if( fb.chained )
        {
            e.feedback = RenderSystem::JahFeedbackOn;
            if( fb.whole.flags & VK_PIPELINE_CREATION_FEEDBACK_VALID_BIT_EXT )
            {
                e.feedback |= RenderSystem::JahFeedbackValid;
                if( fb.whole.flags & VK_PIPELINE_CREATION_FEEDBACK_APPLICATION_PIPELINE_CACHE_HIT_BIT_EXT )
                    e.feedback |= RenderSystem::JahFeedbackHit;
                e.driverMs = double( fb.whole.duration ) / 1.0e6;  // ns
            }
        }
        RenderSystem::_jahNoteCompile( e );
    }
    //-------------------------------------------------------------------------
    void VulkanDevice::initQueues()
    {
        if( !mIsExternal )
        {
            VkQueue queue = 0;
            vkGetDeviceQueue( mDevice, mGraphicsQueue.mFamilyIdx, mGraphicsQueue.mQueueIdx, &queue );
            mGraphicsQueue.init( mDevice, queue, mRenderSystem );

            TODO_findRealPresentQueue;
            mPresentQueue = mGraphicsQueue.mQueue;
        }
        else
        {
            mGraphicsQueue.init( mDevice, mGraphicsQueue.mQueue, mRenderSystem );
        }

#ifdef OGRE_VULKAN_USE_SWAPPY
        SwappyVk_setQueueFamilyIndex( mDevice, mGraphicsQueue.mQueue, mGraphicsQueue.mFamilyIdx );
#endif
        VkQueue queue = 0;

        FastArray<VulkanQueue>::iterator itor = mComputeQueues.begin();
        FastArray<VulkanQueue>::iterator endt = mComputeQueues.end();

        while( itor != endt )
        {
            vkGetDeviceQueue( mDevice, itor->mFamilyIdx, itor->mQueueIdx, &queue );
            itor->init( mDevice, queue, mRenderSystem );
            ++itor;
        }

        itor = mTransferQueues.begin();
        endt = mTransferQueues.end();

        while( itor != endt )
        {
            vkGetDeviceQueue( mDevice, itor->mFamilyIdx, itor->mQueueIdx, &queue );
            itor->init( mDevice, queue, mRenderSystem );
            ++itor;
        }

        // Jahshaka (ENGINE-UPGRADE-ASYNC): the Component, on the first compute queue (none:
        // its off arm). An external device enabled its own features: its timelines are not ours.
        if( mAsyncCompute )  // initQueues again on a live device: the old Component goes first
        {
            mAsyncCompute->_destroy();
            delete mAsyncCompute;
        }
        mAsyncCompute = new VulkanAsyncComputeQueue(
            this, mComputeQueues.empty() ? 0 : &mComputeQueues[0],
            !mIsExternal && mDeviceExtraFeatures.timelineSemaphore );
    }
    //-------------------------------------------------------------------------
    void VulkanDevice::commitAndNextCommandBuffer( SubmissionType::SubmissionType submissionType )
    {
        mGraphicsQueue.endAllEncoders();
        mGraphicsQueue.commitAndNextCommandBuffer( submissionType );
    }
    //-------------------------------------------------------------------------
    void VulkanDevice::stall()
    {
        // We must call flushBoundGpuProgramParameters() now because commitAndNextCommandBuffer() will
        // call flushBoundGpuProgramParameters( SubmissionType::FlushOnly ).
        //
        // Unfortunately that's not enough because that assumes VaoManager::mFrameCount
        // won't change (which normally wouldn't w/ FlushOnly). However our caller is
        // about to do mFrameCount += mDynamicBufferMultiplier.
        //
        // The solution is to tell flushBoundGpuProgramParameters() we're changing frame idx.
        // Calling it again becomes a no-op since mFirstUnflushedAutoParamsBuffer becomes 0.
        //
        // We also *want* mCurrentAutoParamsBufferPtr to become nullptr since it can be reused from
        // scratch. Because we're stalling, it is safe to do so.
        mRenderSystem->flushBoundGpuProgramParameters( SubmissionType::NewFrameIdx );

        // We must flush the cmd buffer and our bindings because we take the
        // moment to delete all delayed buffers and API handles after a stall.
        //
        // We can't have potentially dangling API handles in a cmd buffer.
        // We must submit our current pending work so far and wait until that's done.
        mRenderSystem->resetAllBindings();
        commitAndNextCommandBuffer( SubmissionType::FlushOnly );

        VkResult result = vkDeviceWaitIdle( mDevice );
        checkVkResult( this, result, "vkDeviceWaitIdle" );

        mRenderSystem->_notifyDeviceStalled();
    }
    //-------------------------------------------------------------------------
    void VulkanDevice::stallIgnoringDeviceLost()
    {
        try
        {
            if( !isDeviceLost() )
                stall();
        }
        catch( const RenderingAPIException & )
        {
            if( !isDeviceLost() )
                throw;
        }
    }
    //-------------------------------------------------------------------------
    //-------------------------------------------------------------------------
    //-------------------------------------------------------------------------
    VulkanDevice::SelectedQueue::SelectedQueue() :
        usage( VulkanQueue::NumQueueFamilies ),
        familyIdx( std::numeric_limits<uint32>::max() ),
        queueIdx( 0 )
    {
    }
}  // namespace Ogre
