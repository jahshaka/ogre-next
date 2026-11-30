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

#ifndef _OgreVulkanRenderSystem_H_
#define _OgreVulkanRenderSystem_H_

#include <atomic>
#include <condition_variable>
#include <map>
#include <mutex>
#include "OgreVulkanPrerequisites.h"

#include "OgreHlmsPso.h"
#include "OgreRenderSystem.h"
#include "OgreVulkanDeviceResource.h"
#include "OgreVulkanGlobalBindingTable.h"
#include "OgreVulkanPixelFormatToShaderType.h"
#include "OgreVulkanProgram.h"

#include "OgreVulkanRenderPassDescriptor.h"
#include "Vao/OgreVulkanConstBufferPacked.h"

namespace Ogre
{
    namespace v1
    {
        class HardwareBufferManager;
    }

    struct VulkanExternalInstance;
    struct VulkanHlmsPso;
    class VulkanSupport;
    class VulkanInstance;

    struct VulkanPhysicalDevice
    {
        VkPhysicalDevice physicalDevice;
        uint64 physicalDeviceID[2];
        VkDriverId driverID;
        uint32 apiVersion;
        String title;
    };

    /**
       Implementation of Vulkan as a rendering system.
    */
    class _OgreVulkanExport VulkanRenderSystem final : public RenderSystem,
                                                       protected VulkanDeviceResourceManager
    {
    public:
        /// Jahshaka: one GPU sample's answer (the custom attribute "JahGpuSampleResults"): its id, its duration in ms
        /// (NEGATIVE: a sample that will never have one) and its BEGIN in ms since the device's first answered sample
        /// (only differences between samples are meaningful; 0 for an untimed one) - the host's own times are spans less
        /// the UNION of their children's intervals, which durations alone cannot give (TOP_OF_PIPE siblings overlap).
        struct JahGpuSampleResult
        {
            uint32 sample;
            float  ms;
            double beginMs;
        };

    private:
        bool mInitialized;
#ifdef OGRE_VULKAN_USE_SWAPPY
        bool mSwappyFramePacing;
#endif
        v1::HardwareBufferManager *mHardwareBufferManager;

        VulkanPixelFormatToShaderType mPixelFormatToShaderType;

        VkBuffer mIndirectBuffer;
        unsigned char *mSwIndirectBufferPtr;

        VulkanGpuProgramManager *mShaderManager;
        VulkanProgramFactory *mVulkanProgramFactory0;
        VulkanProgramFactory *mVulkanProgramFactory1;
        VulkanProgramFactory *mVulkanProgramFactory2;
        VulkanProgramFactory *mVulkanProgramFactory3;

        std::shared_ptr<VulkanInstance> mInstance;
        VulkanPhysicalDevice mActiveDevice;

        VulkanSupport *mVulkanSupport;
        std::map<IdString, VulkanSupport *> mAvailableVulkanSupports;

        // TODO: AutoParamsBuffer probably belongs to MetalDevice (because it's per device?)
        typedef vector<ConstBufferPacked *>::type ConstBufferPackedVec;
        ConstBufferPackedVec mAutoParamsBuffer;
        size_t mFirstUnflushedAutoParamsBuffer;
        size_t mAutoParamsBufferIdx;
        uint8 *mCurrentAutoParamsBufferPtr;
        size_t mCurrentAutoParamsBufferSpaceLeft;

        // For v1 rendering.
        v1::IndexData *mCurrentIndexBuffer;
        v1::VertexData *mCurrentVertexBuffer;
        VkPrimitiveTopology mCurrentPrimType;

        VulkanDevice *mDevice;

        /// Jahshaka fork d014b064f+1bccc3f93 (was 0072): the "device lost, not recreated" line is said once.
        bool mReportedDeviceLost = false;

        /// Jahshaka (ENGINE-UPGRADE-ASYNC stage 0): the "jah.frame.head" label is open on the
        /// graphics queue (pushed after a frame's swap, popped + split at the next
        /// _beginFrameOnce). Only ever true under VulkanInstance::jahPassLabelsRequested().
        bool mJahHeadLabelOpen = false;

        VulkanCache *mCache;

        HlmsPso const *mPso;
        HlmsComputePso const *mComputePso;

        /** (Jahshaka fork, SHADER-SYSTEM-1 stage 7.7) THE COMPUTE PIPELINE SHARE: ONE driver pipeline per CONTENT -
            the program's source (its 128-bit hash: HlmsCompute's program key) and its root layout (the program
            manager's one object per layout) - counted by the PSOs holding it (a job's clones, a second scene's).
            A create whose content is BUILDING on another thread waits for that create, never makes a second; at
            0 references the pipeline waits in a bounded LRU pool (kComputePipelinePool, by a use counter, never
            by time), emptied before the device goes (destroyVkResources0). Nothing of a program is held: a
            program's life stays its own. PSOs are made on the render thread and on the background compiler's
            threads: under mJahComputeShareMutex. */
        struct JahComputeShareKey
        {
            uint64                  source[2];
            const VulkanRootLayout *rootLayout;
            bool operator<( const JahComputeShareKey &o ) const
            {
                if( source[0] != o.source[0] )
                    return source[0] < o.source[0];
                if( source[1] != o.source[1] )
                    return source[1] < o.source[1];
                return rootLayout < o.rootLayout;
            }
        };
        struct JahComputeShare
        {
            VkPipeline pipeline = 0;
            uint32     refs = 0u;
            bool       building = false;
            uint64     lastUse = 0u;
        };
        static constexpr size_t kComputePipelinePool = 64u;
        typedef std::map<JahComputeShareKey, JahComputeShare> JahComputeShareMap;
        JahComputeShareMap                       mJahComputeShares;
        std::map<VkPipeline, JahComputeShareKey> mJahComputeShareOf;
        std::mutex                                       mJahComputeShareMutex;
        std::condition_variable                          mJahComputeShareBuilt;
        uint64                                           mJahComputeShareClock = 0u;
        size_t                                           mJahComputePooled = 0u;
        bool                                             mJahComputePoolOpen = true;
        /// A PSO's reference dropped: at 0 into the pool (the least recently used beyond its bound destroyed).
        void jahReleaseComputePipeline( VkPipeline pipeline );

        uint32_t mStencilRefValue;
        bool mStencilEnabled;

        bool mTableDirty;
        bool mComputeTableDirty;
        VulkanGlobalBindingTable mGlobalTable;
        VulkanGlobalBindingTable mComputeTable;
        // Vulkan requires a valid handle when updating descriptors unless nullDescriptor is present
        // So we just use a dummy. The dummy texture we get it from TextureGpuManager which needs
        // to create some anyway for different reasons
        ConstBufferPacked *mDummyBuffer;
        TexBufferPacked *mDummyTexBuffer;
        VkImageView mDummyTextureView;
        VkSampler mDummySampler;

        // clang-format off
        VulkanFrameBufferDescMap    mFrameBufferDescMap;
        VulkanFlushOnlyDescMap      mFlushOnlyDescMap;
        uint32                      mEntriesToFlush;
        bool                        mVpChanged;
        bool                        mInterruptedRenderCommandEncoder;
        // clang-format on

        /// (Jahshaka) atomic: the validation callback sets it on whatever thread made the Vulkan call -
        /// a compile service thread creating a pipeline among them - and the creator reads it
        std::atomic<bool> mValidationError;

        /// Declared here to avoid constant reallocations
        FastArray<VkImageMemoryBarrier> mImageBarriers;

        /// Creates a dummy VkRenderPass for use in PSO creation
        VkRenderPass getVkRenderPass( HlmsPassPso passPso, uint8 &outMrtCount );

        void flushRootLayout();
        void flushRootLayoutCS();

        void createVkResources();
        void destroyVkResources0();
        void destroyVkResources1();

#ifdef JAH_GPU_TIMESTAMPS
        // ---- JAHSHAKA fork 1a81f866a+1bccc3f93 (was 0027): GPU timestamp sampling ------------------
        //
        // Upstream leaves initGPUProfiling / beginGPUSampleProfile /
        // endGPUSampleProfile as empty stubs on Vulkan, so there is no GPU time
        // anywhere in this render system. Jahshaka's render-loop monitor needs
        // it ("we want GPU more than CPU, but we need both" — owner, 2026-09-12)
        // and fills them with plain timestamp queries.
        //
        // ENTIRELY BEHIND THIS DEFINE. Without JAH_GPU_TIMESTAMPS the class has
        // no extra members and the four hooks compile to upstream's empty
        // bodies, byte for byte — which is what a production or packaging build
        // gets (owner decision D3, lock 1 of 2).
        //
        // A POOL IS RECYCLED WHEN ITS RESULTS ARE BACK, NOT AFTER A FIXED
        // NUMBER OF FRAMES. A timestamp write is legal inside a render pass; a
        // query-pool RESET is not, so every reset happens at the START of a
        // frame, outside every encoder, at the one moment the host calls in (the
        // "JahGpuFrameBegin" custom attribute). There each written pool is
        // polled NON-BLOCKING, oldest first (WITH_AVAILABILITY: a query the GPU
        // has not written reads zero in its third word); a pool whose every
        // sample is back is reported and returns to the free list, one that is
        // not keeps waiting — the GPU runs in submission order, so the poll
        // stops at the first pool still in flight. The old fixed pair of pools
        // was read two frames after its frame and reset whatever it held: a
        // frame the GPU had not finished by then (7.1 M id-pass triangles: 1-4
        // of ~570 records carried an id-pass time) lost EVERY sample, silently.
        // Pools are created on demand; Ogre keeps at most its buffer multiplier
        // of frames in flight, so a handful exist. A pool still unanswered after
        // kJahMaxPendingPools newer frames (a lost device) is reported as lost.
        static const uint32 kJahMaxGpuQueries = 4096u;
        static const uint32 kJahMaxPendingPools = 8u;
        /// A sample the pool had no room for. It still rides the stack — that
        /// is how `endGPUSampleProfile` finds its own sample — but no query is
        /// written for it; it is REPORTED with a negative time when its pool
        /// resolves, so the host knows the sample will never arrive. Without
        /// the sentinel the matching `end` popped the ENCLOSING sample and filed
        /// a wrong duration as a real number.
        static const uint32 kJahOverflowQuery = 0xFFFFFFFFu;
        struct JahGpuSample
        {
            uint32 hash;   ///< the caller's id for this sample (hashCache)
            uint32 query;  ///< the begin query index; end is query + 1
            /// The queue its timestamps went to: a flush credits ITS OWN queue's open samples
            /// (the graphics queue's, or the compute queue's under its own flushes).
            const VulkanQueue *queue;
        };
        // ---- Jahshaka (PHOTON-7 stage 10, urgent #64): A FLUSH's BUBBLE, MEASURED ----------------
        //
        // A sample open across a mid-frame submission holds the GPU's idle between the end of
        // the flushed command buffer and the start of the next one (the CPU submits, then
        // records): time no work of the sample's made. The host must tell it from the sample's
        // own work, and it must MEASURE it, never estimate it from the CPU's side. So every
        // flush with a sample open on its queue writes ONE PAIR of timestamps on that queue:
        // phase 0, BOTTOM_OF_PIPE, the last command of the flushed buffer (after its encoders
        // end: everything it holds is done); phase 1, TOP_OF_PIPE, the first command of the
        // next buffer. The bubble is max( 0, t1 - t0 ), credited to every sample open on the
        // queue across the flush. Nothing else is written per flush, and nothing at all while
        // no sample is open (the stack is empty outside a monitor capture).
        //
        // ROOM: the pair takes two queries from the frame's pool, out of the same
        // kJahMaxGpuQueries as the samples (a flush inside a sample is one more pair beside
        // it). A flush with no room, a blocked queue, or a next buffer that opens in another
        // frame's pool (a pair never completed) is reported LOST: each open sample's bubble
        // answer is negative, never 0.
        struct JahGpuBubble
        {
            uint32 query;      ///< phase 0's query; phase 1 is query + 1
            bool complete;     ///< phase 1 was written (the queue's next buffer, the same pool)
            std::vector<uint32> hashes;   ///< every sample open on the queue across the flush
        };
        struct JahGpuOpenFlush
        {
            const VulkanQueue *queue;   ///< the queue whose next buffer writes phase 1
            uint32 pool;                ///< the pool phase 0 went to
            uint32 bubble;              ///< its index in that pool's bubbles
        };
        struct JahGpuPool
        {
            VkQueryPool               pool;
            std::vector<JahGpuSample> samples;   ///< complete pairs written into it
            std::vector<uint32>       lost;      ///< ids that will never have a time
            std::vector<JahGpuBubble> bubbles;   ///< the flushes' pairs written into it
        };
        std::vector<JahGpuOpenFlush> mJahOpenFlushes;   ///< phase 0 written, phase 1 owed
        std::vector<std::pair<uint32, float> > mJahBubbleResults;
        std::vector<JahGpuPool>   mJahPools;     ///< every pool created (index = id)
        std::vector<uint32>       mJahPending;   ///< written pools, oldest first
        std::vector<uint32>       mJahFree;      ///< pools ready for a reset + reuse
        std::vector<uint32>       mJahParked;    ///< "never" answers made with no pool open
        std::vector<JahGpuSample> mJahSampleStack;   ///< samples nest
        std::vector<JahGpuSampleResult> mJahResults;
        /// Readback scratch, sized to what a pool actually wrote rather than to
        /// the whole pool (which was 64 KB every frame).
        FastArray<uint64>         mJahRawResults;
        uint32                    mJahPoolIdx;   ///< the pool being written
        uint32                    mJahNextQuery;
        /// Samples dropped for want of query room, this frame and last — the
        /// honest "this capture's GPU numbers are incomplete" signal, read
        /// through getCustomAttribute( "JahGpuSamplesTruncated" ).
        uint32                    mJahOverflowed;
        uint32                    mJahOverflowedLastFrame;
        float                     mJahTimestampPeriodNs;
        /// The device tick every answered begin is counted from (the first answered sample's): a raw tick in ms
        /// is an epoch-sized double whose ulp (~2.4e-4 ms at 1.8e12 ms) the host's begin + ms would round away.
        uint64                    mJahTimestampBase;
        bool                      mJahTimestampBased;
        bool                      mJahGpuProfiling;
        /// Closes the frame's pool, reports every pool whose results are back,
        /// and resets a free pool for the new frame. Called through
        /// getCustomAttribute( "JahGpuFrameBegin" ).
        void jahGpuFrameBegin();
        /// Reads a written pool without waiting: true (and its results
        /// appended) when every sample in it is back.
        bool jahGpuResolvePool( JahGpuPool &p, bool force );

    public:
        /// THE FLUSH's PHASE 0 (VulkanQueue::commitAndNextCommandBuffer, before endCommandBuffer):
        /// `cmd` is the buffer about to be submitted; `canWrite` false for a queue an async
        /// bracket blocks. A no-op unless a sample is open on `queue`.
        void _jahGpuFlushEnd( VulkanQueue &queue, VkCommandBuffer cmd, bool canWrite );
        /// THE FLUSH's PHASE 1 (VulkanQueue::newCommandBuffer, after vkBeginCommandBuffer): `cmd`
        /// is the queue's new buffer. A no-op unless the queue has a phase 0 owed.
        void _jahGpuFlushNext( const VulkanQueue &queue, VkCommandBuffer cmd );

    private:
#endif

    public:
        VulkanRenderSystem( const NameValuePairList *options );
        ~VulkanRenderSystem() override;

        void shutdown() override;
        const FastArray<VulkanPhysicalDevice> &getVulkanPhysicalDevices() const;
        const VulkanPhysicalDevice &getActiveVulkanPhysicalDevice() const { return mActiveDevice; }
        bool isDeviceLost() override;
        bool validateDevice( bool forceDeviceElection = false ) override;
        void handleDeviceLost();

        const String &getName() const override;
        const String &getFriendlyName() const override;
        void initConfigOptions();
        ConfigOptionMap &getConfigOptions() override;
        void setConfigOption( const String &name, const String &value ) override;
        const char *getPriorityConfigOption( size_t idx ) const override;
        size_t getNumPriorityConfigOptions() const override;
        bool supportsMultithreadedShaderCompilation() const override;
        void loadPipelineCache( DataStreamPtr stream ) override;
        void savePipelineCache( DataStreamPtr stream ) const override;

        HardwareOcclusionQuery *createHardwareOcclusionQuery() override;

        String validateConfigOptions() override;

        RenderSystemCapabilities *createRenderSystemCapabilities() const override;

        /** ANDROID ONLY: Whether to enable/disable Swappy frame pacing.
            It may be disabled by OgreNext if Swappy is causing bugs on the current device.

            Users can cache the value of getSwappyFramePacing() on shutdown to force-disable
            on the next run.

            This call is ignored in other platforms.
        @param bEnable
            Whether to enable or disable.
        @param callingWindow
            For internal use. Leave this set as nullptr.
        */
        void setSwappyFramePacing( bool bEnable, Window *callingWindow = 0 );

        /// ANDROID ONLY: Whether Swappy is enabled. See setSwappyFramePacing().
        bool getSwappyFramePacing() const;

        void resetAllBindings();

        void reinitialise() override;

        Window *_initialise( bool autoCreateWindow,
                             const String &windowTitle = "OGRE Render Window" ) override;

        Window *_createRenderWindow( const String &name, uint32 width, uint32 height, bool fullScreen,
                                     const NameValuePairList *miscParams = 0 ) override;

        String getErrorDescription( long errorNumber ) const override;

        void _useLights( const LightList &lights, unsigned short limit ) override;
        void _setWorldMatrix( const Matrix4 &m ) override;
        void _setViewMatrix( const Matrix4 &m ) override;
        void _setProjectionMatrix( const Matrix4 &m ) override;

        void _setSurfaceParams( const ColourValue &ambient, const ColourValue &diffuse,
                                const ColourValue &specular, const ColourValue &emissive, Real shininess,
                                TrackVertexColourType tracking = TVC_NONE ) override;
        void _setPointSpritesEnabled( bool enabled ) override;
        void _setPointParameters( Real size, bool attenuationEnabled, Real constant, Real linear,
                                  Real quadratic, Real minSize, Real maxSize ) override;

        void flushUAVs();

        void _setParamBuffer( GpuProgramType shaderStage, const VkDescriptorBufferInfo &bufferInfo );
        void _setConstBuffer( size_t slot, const VkDescriptorBufferInfo &bufferInfo );
        void _setConstBufferCS( size_t slot, const VkDescriptorBufferInfo &bufferInfo );
        void _setTexBuffer( size_t slot, VkBufferView bufferView );
        void _setTexBufferCS( size_t slot, VkBufferView bufferView );
        void _setReadOnlyBuffer( size_t slot, const VkDescriptorBufferInfo &bufferInfo );
#ifdef OGRE_VK_WORKAROUND_ADRENO_6xx_READONLY_IS_TBUFFER
        void _setReadOnlyBuffer( size_t slot, VkBufferView bufferView );
#endif

        void _setCurrentDeviceFromTexture( TextureGpu *texture ) override;
        void _setTexture( size_t unit, TextureGpu *texPtr, bool bDepthReadOnly ) override;
        void _setTextures( uint32 slotStart, const DescriptorSetTexture *set,
                           uint32 hazardousTexIdx ) override;
        void _setTextures( uint32 slotStart, const DescriptorSetTexture2 *set ) override;
        void _setSamplers( uint32 slotStart, const DescriptorSetSampler *set ) override;
        void _setTexturesCS( uint32 slotStart, const DescriptorSetTexture *set ) override;
        void _setTexturesCS( uint32 slotStart, const DescriptorSetTexture2 *set ) override;
        void _setSamplersCS( uint32 slotStart, const DescriptorSetSampler *set ) override;
        void _setUavCS( uint32 slotStart, const DescriptorSetUav *set ) override;

        void _setTextureCoordCalculation( size_t unit, TexCoordCalcMethod m,
                                          const Frustum *frustum = 0 ) override;
        void _setTextureBlendMode( size_t unit, const LayerBlendModeEx &bm ) override;
        void _setTextureMatrix( size_t unit, const Matrix4 &xform ) override;

        void _setIndirectBuffer( IndirectBufferPacked *indirectBuffer ) override;

        VulkanFrameBufferDescMap &_getFrameBufferDescMap() { return mFrameBufferDescMap; }
        VulkanFlushOnlyDescMap &_getFlushOnlyDescMap() { return mFlushOnlyDescMap; }
        RenderPassDescriptor *createRenderPassDescriptor() override;

        void _hlmsComputePipelineStateObjectCreated( HlmsComputePso *newPso ) override;
        bool _jahComputeParamsFit( const HlmsComputePso &pso ) const override;
        void _hlmsComputePipelineStateObjectDestroyed( HlmsComputePso *newPso ) override;

        void setStencilBufferParams( uint32 refValue, const StencilParams &stencilParams ) override;

        void _beginFrame() override;
        void _endFrame() override;
        void _beginFrameOnce() override;
        void _endFrameOnce() override;

        void _setHlmsSamplerblock( uint8 texUnit, const HlmsSamplerblock *Samplerblock ) override;
        void _setPipelineStateObject( const HlmsPso *pso ) override;
        void _setComputePso( const HlmsComputePso *pso ) override;

        VertexElementType getColourVertexElementType() const override;

        void _dispatch( const HlmsComputePso &pso ) override;
        /// Jahshaka fork 1bccc3f93+a98e2b0af (was 0032) — GPU-driven dispatch, plus the compute-write ->
        /// indirect-read barrier BarrierSolver cannot express.
        void _dispatchIndirect( const HlmsComputePso &pso, BufferPacked *indirectBuffer,
                                size_t offsetBytes, bool issueBarrier ) override;
        bool supportsIndirectDispatch() const override { return true; }
        /// Jahshaka (ENGINE-UPGRADE-ASYNC-3 stage 1): THE RENDER SYSTEM'S OWN DISPATCH COUNT (every
        /// _dispatch and _dispatchIndirect, ever) - the independent witness an engine's dispatch
        /// door is checked against (a dispatch recorded around the door is seen). OUT OF LINE on
        /// purpose: a host that includes this header under other build settings sees another
        /// layout of this class's late members (measured: the engine read 192 bytes short), so
        /// the count is read by the plugin's own code.
        uint64 _jahGetNumDispatches() const;

        /** Jahshaka (PHOTON-7 stage 10): A BUFFER FILLED ON THE GPU - vkCmdFillBuffer, a transfer
            command on the record queue, through the copy encoder (the same barriers as a GPU copy
            into the buffer: whatever read or wrote it before is waited for, whatever reads it
            after sees the value). Ogre-Next has no GPU clear for a buffer; without one a buffer
            that must start at zero is created with host zeros, which go up through the staging
            buffer (4 MB of them forced a fenced flush and a 13.5 ms GPU idle on one frame).
        @param buffer
            A BT_DEFAULT buffer with no shadow copy (a dynamic one is the host's to write; an
            immutable one is never written after its creation; a shadow copy would go stale):
            refused otherwise.
        @param elemStart, numElems
            The range, in the buffer's elements; numElems is clamped to the buffer's end. The
            byte offset and size must be multiples of 4 (vkCmdFillBuffer's rule): refused
            otherwise.
        @param value
            The 32-bit word every 4 bytes of the range receive. */
        void jahFillBuffer( BufferPacked *buffer, size_t elemStart, size_t numElems, uint32 value );

    private:
        uint64 mJahDispatches = 0u;

    public:

        void _setVertexArrayObject( const VertexArrayObject *vao ) override;

        void _render( const CbDrawCallIndexed *cmd ) override;
        void _render( const CbDrawCallStrip *cmd ) override;
        void _renderEmulated( const CbDrawCallIndexed *cmd ) override;
        void _renderEmulated( const CbDrawCallStrip *cmd ) override;

        void _setRenderOperation( const v1::CbRenderOp *cmd ) override;
        void _render( const v1::CbDrawCallIndexed *cmd ) override;
        void _render( const v1::CbDrawCallStrip *cmd ) override;

        void _render( const v1::RenderOperation &op ) override;

        void bindGpuProgramParameters( GpuProgramType gptype, GpuProgramParametersSharedPtr params,
                                       uint16 variabilityMask ) override;
        void bindGpuProgramPassIterationParameters( GpuProgramType gptype ) override;

        /** Low Level Materials use a params buffer to pass all uniforms. We emulate this using a large
            const buffer to which we write to and bind the regions we need.
            This is done in bindGpuProgramParameters().

            When it runs out of space, we create another one (see mAutoParamsBuffer).

            However:
                - In all cases we must flush buffers before command submission or else the cmds we're
                  about to execute may not see the const buffer data up to date. We don't flush in
                  bindGpuProgramParameters() because we could end up with lots of 4-byte flushes
                  which is seriously inefficient. Flushing the whole thing once at the end is better.
                - We musn't grow indefinitely. On submissionType >= NewFrameIdx, we
                  are certain we can set mAutoParamsBufferIdx = 0 and start over.
        @remarks
            bindGpuProgramParameters() tries to use BT_DYNAMIC_PERSISTENT_COHERENT which doesn't need
            flushing (thus we'd only care about submissionType >= NewFrameIdx to reuse memory).

            However VaoManager cannot guarantee BT_DYNAMIC_PERSISTENT_COHERENT will actually be
            coherent thus we must call unmap( UO_KEEP_PERSISTENT ) anyway.
        @param submissionType
            See SubmissionType::SubmissionType.
        */
        void flushBoundGpuProgramParameters( const SubmissionType::SubmissionType submissionType );

    public:
        /** All pending or queued buffer flushes (i.e. calls to vkFlushMappedMemoryRanges) must be done
            now because we're about to submit commands for execution; and they need to see those
            regions flushed.
        @param submissionType
            See SubmissionType::SubmissionType.
        */
        void flushPendingNonCoherentFlushes( const SubmissionType::SubmissionType submissionType );

        void clearFrameBuffer( RenderPassDescriptor *renderPassDesc, TextureGpu *anyTarget,
                               uint8 mipLevel ) override;

        Real getHorizontalTexelOffset() override;
        Real getVerticalTexelOffset() override;
        Real getMinimumDepthInputValue() override;
        Real getMaximumDepthInputValue() override;

        void preExtraThreadsStarted() override;
        void postExtraThreadsStarted() override;
        void registerThread() override;
        void unregisterThread() override;
        unsigned int getDisplayMonitorCount() const override { return 1; }

        const PixelFormatToShaderType *getPixelFormatToShaderType() const override;

        void flushCommands() override;

        void beginProfileEvent( const String &eventName ) override;
        void endProfileEvent() override;
        void markProfileEvent( const String &event ) override;

        void debugAnnotationPush( const String &event ) override;
        void debugAnnotationPop() override;

        void initGPUProfiling() override;
        void deinitGPUProfiling() override;
        void beginGPUSampleProfile( const String &name, uint32 *hashCache ) override;
        void endGPUSampleProfile( const String &name ) override;

        void endGpuDebuggerFrameCapture( Window *window, const bool bDiscard = false ) override;

        bool hasAnisotropicMipMapFilter() const override { return true; }

        void getCustomAttribute( const String &name, void *pData ) override;

        void setClipPlanesImpl( const PlaneList &clipPlanes ) override;
        void initialiseFromRenderSystemCapabilities( RenderSystemCapabilities *caps,
                                                     Window *primary ) override;

        void beginRenderPassDescriptor( RenderPassDescriptor *desc, TextureGpu *anyTarget,
                                        uint8 mipLevel, const Vector4 *viewportSizes,
                                        const Vector4 *scissors, uint32 numViewports,
                                        bool overlaysEnabled, bool warnIfRtvWasFlushed ) override;
        void executeRenderPassDescriptorDelayedActions( bool officialCall );
        void executeRenderPassDescriptorDelayedActions() override;
        inline void endRenderPassDescriptor( bool isInterruptingRender );
        void endRenderPassDescriptor() override;

        TextureGpu *createDepthBufferFor( TextureGpu *colourTexture, bool preferDepthTexture,
                                          PixelFormatGpu depthBufferFormat, uint16 poolId,
                                          uint8 numViews ) override;

        void notifySwapchainCreated( VulkanWindow *window );
        void notifySwapchainDestroyed( VulkanWindow *window );

        void notifyRenderTextureNonResident( VulkanTextureGpu *texture );

        void endCopyEncoder() override;
        void executeResourceTransition( const ResourceTransitionArray &rstCollection ) override;

        bool _hlmsPipelineStateObjectCreated( HlmsPso *newPso, uint64 deadline ) override;
        void _hlmsPipelineStateObjectDestroyed( HlmsPso *pos ) override;
        void _hlmsMacroblockCreated( HlmsMacroblock *newBlock ) override;
        void _hlmsMacroblockDestroyed( HlmsMacroblock *block ) override;
        void _hlmsBlendblockCreated( HlmsBlendblock *newBlock ) override;
        void _hlmsBlendblockDestroyed( HlmsBlendblock *block ) override;
        void _hlmsSamplerblockCreated( HlmsSamplerblock *newBlock ) override;
        void _hlmsSamplerblockDestroyed( HlmsSamplerblock *block ) override;
        void _descriptorSetTextureCreated( DescriptorSetTexture *newSet ) override;
        void _descriptorSetTextureDestroyed( DescriptorSetTexture *set ) override;
        void _descriptorSetTexture2Created( DescriptorSetTexture2 *newSet ) override;
        void _descriptorSetTexture2Destroyed( DescriptorSetTexture2 *set ) override;
        void _descriptorSetSamplerCreated( DescriptorSetSampler *newSet ) override;
        void _descriptorSetSamplerDestroyed( DescriptorSetSampler *set ) override;
        void _descriptorSetUavCreated( DescriptorSetUav *newSet ) override;
        void _descriptorSetUavDestroyed( DescriptorSetUav *set ) override;

        SampleDescription validateSampleDescription( const SampleDescription &sampleDesc,
                                                     PixelFormatGpu format,
                                                     uint32 textureFlags ) override;
        VulkanDevice *getVulkanDevice() const { return mDevice; }
        void _notifyDeviceStalled();

        void _notifyActiveEncoderEnded( bool callEndRenderPassDesc );
        void _notifyActiveComputeEnded();

        void debugCallback();

        bool isSameLayout( ResourceLayout::Layout a, ResourceLayout::Layout b, const TextureGpu *texture,
                           bool bIsDebugCheck ) const override;
    };
}  // namespace Ogre

#endif
