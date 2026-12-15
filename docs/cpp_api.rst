C++ API Reference
=================

This reference organizes the MSCCL++ C++ API into two main categories: :ref:`host-side-interfaces` for CPU code and :ref:`device-side-interfaces` for GPU kernels. Components that are used in both host and device code are documented in the Device-Side Interfaces section.

.. _host-side-interfaces:

Host-Side Interfaces
--------------------

These are the interfaces used in CPU code to set up connections, manage memory, and coordinate operations.

Bootstrap and Process Coordination
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. doxygenclass:: mscclpp::Bootstrap
   :members:

.. doxygenclass:: mscclpp::TcpBootstrap
   :members:

.. doxygentypedef:: mscclpp::UniqueId

.. doxygenvariable:: mscclpp::UniqueIdBytes

Connection Setup and Memory Management
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. doxygenclass:: mscclpp::Connection
   :members:

.. doxygenclass:: mscclpp::Context
   :members:

.. doxygenclass:: mscclpp::Communicator
   :members:

.. doxygenstruct:: mscclpp::Device
   :members:

.. doxygenclass:: mscclpp::Endpoint
   :members:

.. doxygenstruct:: mscclpp::EndpointConfig
   :members:

.. doxygenclass:: mscclpp::NvlsConnection
   :members:

.. doxygenclass:: mscclpp::RegisteredMemory
   :members:

.. doxygenclass:: mscclpp::TransportFlags
   :members:

.. doxygenenum:: mscclpp::DeviceType

.. doxygenenum:: mscclpp::ReceiveVisibility

.. doxygenenum:: mscclpp::Transport

.. doxygenfunction:: mscclpp::connectNvlsCollective

Semaphores
~~~~~~~~~~

.. doxygenclass:: mscclpp::Host2DeviceSemaphore
   :members:

.. doxygenclass:: mscclpp::Host2HostSemaphore
   :members:

.. doxygenclass:: mscclpp::MemoryDevice2DeviceSemaphore
   :members:

.. doxygenclass:: mscclpp::PortDevice2DeviceSemaphore
   :members:

.. doxygenclass:: mscclpp::Semaphore
   :members:

.. doxygenclass:: mscclpp::SemaphoreStub
   :members:

Channels
~~~~~~~~

.. doxygenstruct:: mscclpp::BaseMemoryChannel
   :members:

.. doxygenstruct:: mscclpp::BasePortChannel
   :members:

.. doxygenstruct:: mscclpp::MemoryChannel
   :members:

.. doxygenstruct:: mscclpp::PortChannel
   :members:

.. doxygenclass:: mscclpp::HybridPortChannel
   :members:

.. doxygenfunction:: mscclpp::defaultLl16Threshold

.. doxygenfunction:: mscclpp::defaultPerQpLl16Threshold

.. doxygenstruct:: mscclpp::SwitchChannel
   :members:

Proxy Service and FIFO Management
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. doxygenclass:: mscclpp::BaseProxyService
   :members:

.. doxygenclass:: mscclpp::Fifo
   :members:

.. doxygenclass:: mscclpp::Proxy
   :members:

.. doxygenclass:: mscclpp::ProxyService
   :members:

.. doxygentypedef:: mscclpp::ProxyHandler

.. doxygenenum:: mscclpp::ProxyHandlerResult

.. doxygenvariable:: mscclpp::DEFAULT_FIFO_SIZE

Utilities
~~~~~~~~~

.. doxygenstruct:: mscclpp::AvoidCudaGraphCaptureGuard
   :members:

.. doxygenstruct:: mscclpp::CudaStreamWithFlags
   :members:

.. doxygenclass:: mscclpp::GpuBuffer
   :members:

.. doxygenenum:: mscclpp::GpuBufferGranularity

.. doxygenclass:: mscclpp::GpuStream
   :members:

.. doxygenclass:: mscclpp::GpuStreamPool
   :members:

.. doxygenfunction:: mscclpp::getDeviceNumaNode

.. doxygenfunction:: mscclpp::getHostName

.. doxygenfunction:: mscclpp::getIBDeviceCount

.. doxygenfunction:: mscclpp::getIBDeviceName

.. doxygenfunction:: mscclpp::getIBTransportByDeviceName

.. doxygenfunction:: mscclpp::gpuMemcpy

.. doxygenfunction:: mscclpp::gpuMemcpyAsync

.. doxygenfunction:: mscclpp::gpuStreamPool

.. doxygenfunction:: mscclpp::isCuMemMapAllocated

.. doxygenfunction:: mscclpp::isNvlsSupported

.. doxygenfunction:: mscclpp::numaBind

Executor Interface
~~~~~~~~~~~~~~~~~~

.. doxygenclass:: mscclpp::ExecutionPlan
   :members:

.. doxygenclass:: mscclpp::Executor
   :members:

.. doxygenenum:: mscclpp::DataType

.. doxygenenum:: mscclpp::PacketType

Environment and Configuration
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. doxygenclass:: mscclpp::Env
   :members:

.. doxygenfunction:: mscclpp::env

Error Handling
~~~~~~~~~~~~~~

.. doxygenclass:: mscclpp::BaseError
   :members:

.. doxygenclass:: mscclpp::CudaError
   :members:

.. doxygenclass:: mscclpp::CuError
   :members:

.. doxygenclass:: mscclpp::Error
   :members:

.. doxygenclass:: mscclpp::IbError
   :members:

.. doxygenclass:: mscclpp::SysError
   :members:

.. doxygenenum:: mscclpp::ErrorCode

.. doxygenfunction:: mscclpp::errorToString

Version
~~~~~~~

.. doxygenfunction:: mscclpp::version

Macro Functions
~~~~~~~~~~~~~~~

.. doxygendefine:: MSCCLPP_CUDATHROW

.. doxygendefine:: MSCCLPP_CUTHROW


.. _device-side-interfaces:

Device-Side Interfaces
----------------------

These device-side handle structures provide GPU kernel interfaces for MSCCL++ communication primitives. They are designed to be used directly in CUDA/HIP device code.

Channel Device Interfaces
~~~~~~~~~~~~~~~~~~~~~~~~~

GPU channel types consistently use ``DeviceHandle`` names for non-owning state.
``BasePortChannelDeviceHandle<Backend>`` and ``PortChannelDeviceHandle<Backend>`` default to Host;
the Memory and Switch handle types remain concrete. Header filenames and Python API names are unchanged.

Construct ``BasePortChannel`` with a Host semaphore ID, semaphore and proxy, or a Device semaphore.
``PortChannel`` additionally binds Host source/destination memory IDs or Device registered memories.
For initialized ``MemoryChannel memory`` and Host-backed ``PortChannel host``:

.. code-block:: cpp

   using Backend = mscclpp::PortChannelBackend;
   mscclpp::DeviceHandle<mscclpp::MemoryChannel> memoryHandle = mscclpp::deviceHandle(memory);
   mscclpp::DeviceHandle<mscclpp::PortChannel, Backend::Host> hostHandle =
       mscclpp::deviceHandle<Backend::Host>(host);

Port extraction requires one Host, Device, or DeviceNoAtomic selector; fixed Memory/Switch extraction uses no selector.
Unsupported selectors or counts, including omitted Port selectors, are compile-time errors.
The alias follows the member call's exact result type on ``Owner&``; helpers use a named lvalue and
preserve const/reference results without extending owner lifetime. Keep owners and buffers alive during GPU use.
Port extraction throws ``Error`` with ``ErrorCode::InvalidUsage`` for unassigned/mismatched owner or
binding state, moved semaphores, or invalid Device registrations. Host registry ID0 is valid.
Copies share semaphore/counter ownership and retain memory bindings. Same-backend base-only replacement
requires compatible proxy/connection/regions; prefer whole-owner assignment to rebind.

Port source migration:

* Replace ``BasePortChannel<B>`` / ``PortChannel<B>`` with the bare owner names.
* Replace ``Channel::DeviceHandle`` with ``Channel::DeviceHandle<B>``; generic Port types use
  ``mscclpp::DeviceHandle<Channel, B>``.
* Use ``channel.deviceHandle<B>()`` or ``mscclpp::deviceHandle<B>(channel)``; neither has a default backend.

``SmChannelDeviceHandle`` remains a deprecated direct alias to ``MemoryChannelDeviceHandle``.
In type positions, use ``PortChannelDeviceHandle<>*`` rather than ``PortChannelDeviceHandle*``, and
likewise for the base GPU handle. This is a limited source-compatibility break, not a binary-compatibility
guarantee. Rebuild consumers.

.. doxygenstruct:: mscclpp::BaseMemoryChannelDeviceHandle
   :members:

.. doxygenstruct:: mscclpp::BasePortChannelDeviceHandle< PortChannelBackend::Host >
   :members:

.. doxygenstruct:: mscclpp::BasePortChannelDeviceHandle< PortChannelBackend::Device >
   :members:

.. doxygenstruct:: mscclpp::BasePortChannelDeviceHandle< PortChannelBackend::DeviceNoAtomic >
   :members:

.. doxygenunion:: mscclpp::LL16Packet

.. doxygenunion:: mscclpp::LL8Packet

.. doxygenstruct:: mscclpp::MemoryChannelDeviceHandle
   :members:

.. doxygenstruct:: mscclpp::PortChannelDeviceHandle< PortChannelBackend::Host >
   :members:

.. doxygenstruct:: mscclpp::PortChannelDeviceHandle< PortChannelBackend::Device >
   :members:

.. doxygenstruct:: mscclpp::PortChannelDeviceHandle< PortChannelBackend::DeviceNoAtomic >
   :members:

.. doxygenstruct:: mscclpp::HybridPortChannelState
   :members:

.. doxygenstruct:: mscclpp::HybridPortChannelDeviceHandle
   :members:

.. doxygenenum:: mscclpp::HybridReceiveMode

.. doxygenfunction:: mscclpp::completeMultiQpReceiveVisibilityBlock

.. doxygenfunction:: mscclpp::hybridAlltoAllWaveBlock

.. doxygenfunction:: mscclpp::hybridAlltoAllUniformWaveBlock

.. doxygenstruct:: mscclpp::SwitchChannelDeviceHandle
   :members:

.. doxygentypedef:: mscclpp::LLPacket

.. doxygentypedef:: mscclpp::MemoryId

.. doxygentypedef:: mscclpp::SemaphoreId

Semaphore Device Interfaces
~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. doxygenstruct:: mscclpp::Host2DeviceSemaphoreDeviceHandle
   :members:

.. doxygenstruct:: mscclpp::MemoryDevice2DeviceSemaphoreDeviceHandle
   :members:

.. doxygenstruct:: mscclpp::PortDevice2DeviceSemaphoreDeviceHandle
   :members:

FIFO Device Interfaces
~~~~~~~~~~~~~~~~~~~~~~

.. doxygenstruct:: mscclpp::FifoDeviceHandle
   :members:

.. doxygenunion:: mscclpp::ProxyTrigger

.. doxygenvariable:: mscclpp::TriggerBitsFifoReserved

.. doxygenvariable:: mscclpp::TriggerBitsMemoryId

.. doxygenvariable:: mscclpp::TriggerBitsOffset

.. doxygenvariable:: mscclpp::TriggerBitsSemaphoreId

.. doxygenvariable:: mscclpp::TriggerBitsSize

.. doxygenvariable:: mscclpp::TriggerBitsType

.. doxygentypedef:: mscclpp::TriggerType

.. doxygenvariable:: mscclpp::TriggerData

.. doxygenvariable:: mscclpp::TriggerFlag

.. doxygenvariable:: mscclpp::TriggerSync

Device Utilities
~~~~~~~~~~~~~~~~

.. doxygendefine:: MSCCLPP_BULK_AVAILABLE

.. doxygenstruct:: mscclpp::BulkBarrier
   :members:

.. doxygenenum:: mscclpp::BulkRedOp

.. doxygenfunction:: mscclpp::bulkLoad

.. doxygenfunction:: mscclpp::bulkStore

.. doxygenfunction:: mscclpp::bulkReduceStore

.. doxygenfunction:: mscclpp::bulkStoreCommit

.. doxygenfunction:: mscclpp::bulkStoreWait

.. doxygenfunction:: mscclpp::bulkStoreWaitSource

.. doxygenfunction:: mscclpp::bulkFence

.. doxygenstruct:: mscclpp::DeviceSemaphore
   :members:

.. doxygenstruct:: mscclpp::DeviceSyncer
   :members:

.. doxygenunion:: mscclpp::VectorType

.. doxygenstruct:: mscclpp::Words
   :members:

.. doxygenfunction:: mscclpp::copy

.. doxygenfunction:: mscclpp::copyFromPackets

.. doxygenfunction:: mscclpp::copyToPackets

Atomics
~~~~~~~

.. doxygenvariable:: mscclpp::memoryOrderAcqRel

.. doxygenvariable:: mscclpp::memoryOrderAcquire

.. doxygenvariable:: mscclpp::memoryOrderRelaxed

.. doxygenvariable:: mscclpp::memoryOrderRelease

.. doxygenvariable:: mscclpp::memoryOrderSeqCst

.. doxygenvariable:: mscclpp::scopeDevice

.. doxygenvariable:: mscclpp::scopeSystem

.. doxygenfunction:: mscclpp::atomicFetchAdd

.. doxygenfunction:: mscclpp::atomicLoad

.. doxygenfunction:: mscclpp::atomicStore

Vector Data Types
~~~~~~~~~~~~~~~~~

.. doxygentypedef:: mscclpp::bf16x2

.. doxygentypedef:: mscclpp::bf16x4

.. doxygentypedef:: mscclpp::bf16x8

.. doxygentypedef:: mscclpp::f16x2

.. doxygentypedef:: mscclpp::f16x4

.. doxygentypedef:: mscclpp::f16x8

.. doxygentypedef:: mscclpp::f32x1

.. doxygentypedef:: mscclpp::f32x2

.. doxygentypedef:: mscclpp::f32x4

.. doxygentypedef:: mscclpp::f64x1

.. doxygentypedef:: mscclpp::i32x1

.. doxygentypedef:: mscclpp::i32x2

.. doxygentypedef:: mscclpp::i32x4

.. doxygentypedef:: mscclpp::u32x1

.. doxygentypedef:: mscclpp::u32x2

.. doxygentypedef:: mscclpp::u32x4

Macro Functions
~~~~~~~~~~~~~~~

.. doxygendefine:: MSCCLPP_ASSERT_DEVICE

.. doxygendefine:: OR_POLL_MAYBE_JAILBREAK

.. doxygendefine:: POLL_MAYBE_JAILBREAK
