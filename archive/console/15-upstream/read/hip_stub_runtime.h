#pragma once
#include <cstddef>
#include <cstdint>
enum hipError_t { hipSuccess = 0, hipErrorNotReady = 600, hipErrorOutOfMemory = 2, hipErrorPeerAccessAlreadyEnabled = 704, hipErrorStreamCaptureUnsupported = 900, hipErrorInvalidValue = 1 };
typedef struct ihipStream_t* hipStream_t; typedef struct ihipEvent_t* hipEvent_t; typedef struct ihipGraph* hipGraph_t;
typedef struct hipGraphExec* hipGraphExec_t; typedef struct hipGraphNode* hipGraphNode_t;
enum hipFuncAttribute { hipFuncAttributeMaxDynamicSharedMemorySize = 8, hipFuncAttributePreferredSharedMemoryCarveout = 9 };
enum hipStreamCaptureStatus { hipStreamCaptureStatusNone = 0, hipStreamCaptureStatusActive, hipStreamCaptureStatusInvalidated };
enum hipStreamCaptureMode { hipStreamCaptureModeGlobal = 0, hipStreamCaptureModeThreadLocal, hipStreamCaptureModeRelaxed };
enum hipGraphNodeType { hipGraphNodeTypeKernel = 0, hipGraphNodeTypeMemcpy, hipGraphNodeTypeMemset, hipGraphNodeTypeHost, hipGraphNodeTypeEmpty };
enum hipMemcpyKind { hipMemcpyHostToHost = 0, hipMemcpyHostToDevice, hipMemcpyDeviceToHost, hipMemcpyDeviceToDevice, hipMemcpyDefault };
enum hipDeviceAttribute_t { hipDeviceAttributeClockRate, hipDeviceAttributeComputeCapabilityMajor, hipDeviceAttributeComputeCapabilityMinor, hipDeviceAttributeIntegrated, hipDeviceAttributeMaxSharedMemoryPerBlock, hipDeviceAttributeMemoryBusWidth, hipDeviceAttributeMemoryClockRate, hipDeviceAttributeMultiprocessorCount };
struct dim3 { unsigned x = 1, y = 1, z = 1; dim3(unsigned a = 1, unsigned b = 1, unsigned c = 1) : x(a), y(b), z(c) {} };
struct hipKernelNodeParams { dim3 blockDim; void** extra; void* func; dim3 gridDim; void** kernelParams; unsigned sharedMemBytes; };
struct hipDeviceProp_t { char name[256]; char gcnArchName[256]; size_t totalGlobalMem; int multiProcessorCount; int major; int minor; int integrated; int pciBusID; int pciDeviceID; int pciDomainID; size_t sharedMemPerBlock; int warpSize; int clockRate; int memoryClockRate; int memoryBusWidth; int l2CacheSize; int maxThreadsPerBlock; size_t sharedMemPerBlockOptin; int canMapHostMemory; int managedMemory; int concurrentKernels; int asyncEngineCount; int unifiedAddressing; int computeMode; int maxSharedMemoryPerMultiProcessor; int regsPerBlock; int isMultiGpuBoard; char uuid[16]; };
typedef void (*hipHostFn_t)(void*);
#define HIP_SYMBOL(x) (&(x))
#define __host__
#define __device__
#define __global__
#define __forceinline__ inline
#define __shared__
#define __launch_bounds__(...)
constexpr unsigned hipEventBlockingSync = 1u;
constexpr unsigned hipEventDisableTiming = 1u;
constexpr unsigned hipHostAllocDefault = 1u;
constexpr unsigned hipHostAllocMapped = 1u;
constexpr unsigned hipHostAllocPortable = 1u;
constexpr unsigned hipHostMallocCoherent = 1u;
constexpr unsigned hipHostMallocDefault = 1u;
constexpr unsigned hipHostMallocMapped = 1u;
constexpr unsigned hipHostMallocPortable = 1u;
constexpr unsigned hipHostRegisterMapped = 1u;
constexpr unsigned hipHostRegisterPortable = 1u;
constexpr unsigned hipHostRegisterReadOnly = 1u;
constexpr unsigned hipStreamNonBlocking = 1u;
template <class... A> inline hipError_t hipDeviceCanAccessPeer(A&&...) { return hipSuccess; }
template <class... A> inline hipError_t hipDeviceDisablePeerAccess(A&&...) { return hipSuccess; }
template <class... A> inline hipError_t hipDeviceEnablePeerAccess(A&&...) { return hipSuccess; }
template <class... A> inline hipError_t hipDeviceGetAttribute(A&&...) { return hipSuccess; }
template <class... A> inline hipError_t hipDeviceGetStreamPriorityRange(A&&...) { return hipSuccess; }
template <class... A> inline hipError_t hipDeviceSynchronize(A&&...) { return hipSuccess; }
template <class... A> inline hipError_t hipDriverGetVersion(A&&...) { return hipSuccess; }
template <class... A> inline hipError_t hipEventCreate(A&&...) { return hipSuccess; }
template <class... A> inline hipError_t hipEventCreateWithFlags(A&&...) { return hipSuccess; }
template <class... A> inline hipError_t hipEventDestroy(A&&...) { return hipSuccess; }
template <class... A> inline hipError_t hipEventElapsedTime(A&&...) { return hipSuccess; }
template <class... A> inline hipError_t hipEventQuery(A&&...) { return hipSuccess; }
template <class... A> inline hipError_t hipEventRecord(A&&...) { return hipSuccess; }
template <class... A> inline hipError_t hipEventSynchronize(A&&...) { return hipSuccess; }
template <class... A> inline hipError_t hipFree(A&&...) { return hipSuccess; }
template <class... A> inline hipError_t hipFreeHost(A&&...) { return hipSuccess; }
template <class... A> inline hipError_t hipFuncSetAttribute(A&&...) { return hipSuccess; }
template <class... A> inline hipError_t hipGetDevice(A&&...) { return hipSuccess; }
template <class... A> inline hipError_t hipGetDeviceCount(A&&...) { return hipSuccess; }
template <class... A> inline hipError_t hipGetDeviceProperties(A&&...) { return hipSuccess; }
template <class... A> inline hipError_t hipGetLastError(A&&...) { return hipSuccess; }
template <class... A> inline hipError_t hipGraphDestroy(A&&...) { return hipSuccess; }
template <class... A> inline hipError_t hipGraphExecDestroy(A&&...) { return hipSuccess; }
template <class... A> inline hipError_t hipGraphGetNodes(A&&...) { return hipSuccess; }
template <class... A> inline hipError_t hipGraphInstantiate(A&&...) { return hipSuccess; }
template <class... A> inline hipError_t hipGraphInstantiateWithFlags(A&&...) { return hipSuccess; }
template <class... A> inline hipError_t hipGraphKernelNodeGetParams(A&&...) { return hipSuccess; }
template <class... A> inline hipError_t hipGraphLaunch(A&&...) { return hipSuccess; }
template <class... A> inline hipError_t hipGraphNodeGetType(A&&...) { return hipSuccess; }
template <class... A> inline hipError_t hipGraphUpload(A&&...) { return hipSuccess; }
template <class... A> inline hipError_t hipHostFree(A&&...) { return hipSuccess; }
template <class... A> inline hipError_t hipHostGetDevicePointer(A&&...) { return hipSuccess; }
template <class... A> inline hipError_t hipHostGetFlags(A&&...) { return hipSuccess; }
template <class... A> inline hipError_t hipHostMalloc(A&&...) { return hipSuccess; }
template <class... A> inline hipError_t hipHostRegister(A&&...) { return hipSuccess; }
template <class... A> inline hipError_t hipHostUnregister(A&&...) { return hipSuccess; }
template <class... A> inline hipError_t hipLaunchHostFunc(A&&...) { return hipSuccess; }
template <class... A> inline hipError_t hipMalloc(A&&...) { return hipSuccess; }
template <class... A> inline hipError_t hipMemcpy(A&&...) { return hipSuccess; }
template <class... A> inline hipError_t hipMemcpy2DAsync(A&&...) { return hipSuccess; }
template <class... A> inline hipError_t hipMemcpyAsync(A&&...) { return hipSuccess; }
template <class... A> inline hipError_t hipMemcpyPeer(A&&...) { return hipSuccess; }
template <class... A> inline hipError_t hipMemcpyPeerAsync(A&&...) { return hipSuccess; }
template <class... A> inline hipError_t hipMemcpyToSymbol(A&&...) { return hipSuccess; }
template <class... A> inline hipError_t hipMemcpyFromSymbol(A&&...) { return hipSuccess; }
template <class... A> inline hipError_t hipMemGetInfo(A&&...) { return hipSuccess; }
template <class... A> inline hipError_t hipMemset(A&&...) { return hipSuccess; }
template <class... A> inline hipError_t hipMemsetAsync(A&&...) { return hipSuccess; }
template <class... A> inline hipError_t hipPeekAtLastError(A&&...) { return hipSuccess; }
template <class... A> inline hipError_t hipRuntimeGetVersion(A&&...) { return hipSuccess; }
template <class... A> inline hipError_t hipSetDevice(A&&...) { return hipSuccess; }
template <class... A> inline hipError_t hipStreamBeginCapture(A&&...) { return hipSuccess; }
template <class... A> inline hipError_t hipStreamCreate(A&&...) { return hipSuccess; }
template <class... A> inline hipError_t hipStreamCreateWithFlags(A&&...) { return hipSuccess; }
template <class... A> inline hipError_t hipStreamCreateWithPriority(A&&...) { return hipSuccess; }
template <class... A> inline hipError_t hipStreamDestroy(A&&...) { return hipSuccess; }
template <class... A> inline hipError_t hipStreamEndCapture(A&&...) { return hipSuccess; }
template <class... A> inline hipError_t hipStreamIsCapturing(A&&...) { return hipSuccess; }
template <class... A> inline hipError_t hipStreamQuery(A&&...) { return hipSuccess; }
template <class... A> inline hipError_t hipStreamSynchronize(A&&...) { return hipSuccess; }
template <class... A> inline hipError_t hipStreamWaitEvent(A&&...) { return hipSuccess; }
template <class... A> inline hipError_t hipGraphNodeGetDependencies(A&&...) { return hipSuccess; }
template <class... A> inline hipError_t hipStreamGetCaptureInfo(A&&...) { return hipSuccess; }
template <class... A> inline hipError_t hipStreamGetCaptureInfo_v2(A&&...) { return hipSuccess; }
template <class... A> inline hipError_t hipGraphNodeGetDependencies_v2(A&&...) { return hipSuccess; }
template <class... A> inline hipError_t hipStreamUpdateCaptureDependencies(A&&...) { return hipSuccess; }
template <class... A> inline hipError_t hipGraphNodeSetParams(A&&...) { return hipSuccess; }
template <class... A> inline hipError_t hipDeviceGetPCIBusId(A&&...) { return hipSuccess; }
template <class... A> inline hipError_t hipPointerGetAttributes(A&&...) { return hipSuccess; }
template <class... A> inline hipError_t hipMallocManaged(A&&...) { return hipSuccess; }
template <class... A> inline hipError_t hipMemAdvise(A&&...) { return hipSuccess; }
template <class... A> inline hipError_t hipMemPrefetchAsync(A&&...) { return hipSuccess; }
template <class... A> inline hipError_t hipMallocAsync(A&&...) { return hipSuccess; }
template <class... A> inline hipError_t hipFreeAsync(A&&...) { return hipSuccess; }
template <class... A> inline hipError_t hipStreamAddCallback(A&&...) { return hipSuccess; }
template <class... A> inline hipError_t hipGraphAddKernelNode(A&&...) { return hipSuccess; }
template <class... A> inline hipError_t hipModuleLoad(A&&...) { return hipSuccess; }
template <class... A> inline hipError_t hipCtxSynchronize(A&&...) { return hipSuccess; }
template <class... A> inline hipError_t hipGraphExecKernelNodeSetParams(A&&...) { return hipSuccess; }
template <class... A> inline hipError_t hipMemcpyHtoD(A&&...) { return hipSuccess; }
template <class... A> inline hipError_t hipMemcpyDtoH(A&&...) { return hipSuccess; }
template <class... A> inline hipError_t hipDeviceReset(A&&...) { return hipSuccess; }
template <class... A> inline hipError_t hipStreamGetPriority(A&&...) { return hipSuccess; }
template <class... A> inline hipError_t hipGetDeviceFlags(A&&...) { return hipSuccess; }
template <class... A> inline hipError_t hipSetDeviceFlags(A&&...) { return hipSuccess; }
template <class... A> inline hipError_t hipExtMallocWithFlags(A&&...) { return hipSuccess; }
template <class... A> inline hipError_t hipMemAllocHost(A&&...) { return hipSuccess; }
template <class... A> inline hipError_t hipHostAllocWithFlags(A&&...) { return hipSuccess; }
inline const char* hipGetErrorString(hipError_t) { return ""; }
inline const char* hipKernelNameRefByPtr(const void*, hipStream_t = nullptr) { return ""; }
