//! Thin CUDA driver API wrapper over `cuda-core::sys` for device buffers, pinned host memory,
//! module/function loading, and CUDA graph capture/launch.

use anyhow::{Result, bail};
use cuda_core::sys;
use std::ffi::c_void;

pub fn check(r: sys::CUresult, what: &str) -> Result<()> {
    if r != sys::cudaError_enum_CUDA_SUCCESS {
        bail!("{what}: CUDA error {r:?}");
    }
    Ok(())
}

pub struct DBuf {
    pub ptr: u64,
    pub bytes: usize,
}

unsafe impl Send for DBuf {}
unsafe impl Sync for DBuf {}

impl DBuf {
    pub fn new(bytes: usize) -> Result<DBuf> {
        let mut p: sys::CUdeviceptr = 0;
        let alloc = bytes.max(256);
        check(unsafe { sys::cuMemAlloc_v2(&mut p, alloc) }, "cuMemAlloc")?;
        check(unsafe { sys::cuMemsetD8_v2(p, 0, alloc) }, "cuMemset")?;
        Ok(DBuf {
            ptr: p as u64,
            bytes: alloc,
        })
    }

    pub fn at(&self, byte_off: usize) -> u64 {
        self.ptr + byte_off as u64
    }
}

impl Drop for DBuf {
    fn drop(&mut self) {
        unsafe { sys::cuMemFree_v2(self.ptr as sys::CUdeviceptr) };
    }
}

pub fn upload_into<T: Copy>(dst: u64, data: &[T], stream: sys::CUstream) -> Result<()> {
    let bytes = std::mem::size_of_val(data);
    if bytes > 0 {
        sync(stream)?;
        check(
            unsafe { sys::cuMemcpyHtoD_v2(dst, data.as_ptr() as *const c_void, bytes) },
            "cuMemcpyHtoD_into",
        )?;
    }
    Ok(())
}

pub fn upload<T: Copy>(data: &[T]) -> Result<DBuf> {
    let bytes = std::mem::size_of_val(data);
    let b = DBuf::new(bytes)?;
    if bytes > 0 {
        check(
            unsafe { sys::cuMemcpyHtoD_v2(b.ptr, data.as_ptr() as *const c_void, bytes) },
            "cuMemcpyHtoD",
        )?;
    }
    Ok(b)
}

pub fn download<T: Copy + Default>(src: &DBuf, len: usize) -> Result<Vec<T>> {
    let mut out = vec![T::default(); len];
    let bytes = len * std::mem::size_of::<T>();
    if bytes > 0 {
        check(
            unsafe { sys::cuMemcpyDtoH_v2(out.as_mut_ptr() as *mut c_void, src.ptr, bytes) },
            "cuMemcpyDtoH",
        )?;
    }
    Ok(out)
}

pub struct Pinned<T: Copy> {
    ptr: *mut T,
    len: usize,
}

unsafe impl<T: Copy> Send for Pinned<T> {}

impl<T: Copy> Pinned<T> {
    pub fn new(len: usize) -> Result<Self> {
        let mut p: *mut c_void = std::ptr::null_mut();
        let bytes = (len * std::mem::size_of::<T>()).max(256);
        check(unsafe { sys::cuMemAllocHost_v2(&mut p, bytes) }, "cuMemAllocHost")?;
        unsafe { std::ptr::write_bytes(p as *mut u8, 0, bytes) };
        Ok(Pinned {
            ptr: p as *mut T,
            len,
        })
    }

    pub fn as_slice(&self) -> &[T] {
        unsafe { std::slice::from_raw_parts(self.ptr, self.len) }
    }

    pub fn as_mut_slice(&mut self) -> &mut [T] {
        unsafe { std::slice::from_raw_parts_mut(self.ptr, self.len) }
    }

    pub fn ptr(&self) -> *mut T {
        self.ptr
    }
}

impl<T: Copy> Drop for Pinned<T> {
    fn drop(&mut self) {
        unsafe { sys::cuMemFreeHost(self.ptr as *mut c_void) };
    }
}

pub fn htod_async<T: Copy>(dst: u64, src: &Pinned<T>, n: usize, stream: sys::CUstream) -> Result<()> {
    check(
        unsafe {
            sys::cuMemcpyHtoDAsync_v2(
                dst,
                src.ptr as *const c_void,
                n * std::mem::size_of::<T>(),
                stream,
            )
        },
        "cuMemcpyHtoDAsync",
    )
}

pub fn dtoh_async<T: Copy>(
    dst: &mut Pinned<T>,
    src: u64,
    n: usize,
    stream: sys::CUstream,
) -> Result<()> {
    check(
        unsafe {
            sys::cuMemcpyDtoHAsync_v2(
                dst.ptr as *mut c_void,
                src,
                n * std::mem::size_of::<T>(),
                stream,
            )
        },
        "cuMemcpyDtoHAsync",
    )
}

pub fn sync(stream: sys::CUstream) -> Result<()> {
    check(unsafe { sys::cuStreamSynchronize(stream) }, "cuStreamSynchronize")
}

pub fn ctx_sync() -> Result<()> {
    check(unsafe { sys::cuCtxSynchronize() }, "cuCtxSynchronize")
}

pub fn set_max_dyn_smem(f: sys::CUfunction, bytes: usize) -> Result<()> {
    check(
        unsafe {
            sys::cuFuncSetAttribute(
                f,
                sys::CUfunction_attribute_enum_CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES,
                bytes as i32,
            )
        },
        "cuFuncSetAttribute",
    )
}

pub fn func_regs_local(f: sys::CUfunction) -> (i32, i32) {
    let (mut r, mut l) = (0, 0);
    unsafe {
        sys::cuFuncGetAttribute(
            &mut r,
            sys::CUfunction_attribute_enum_CU_FUNC_ATTRIBUTE_NUM_REGS,
            f,
        );
        sys::cuFuncGetAttribute(
            &mut l,
            sys::CUfunction_attribute_enum_CU_FUNC_ATTRIBUTE_LOCAL_SIZE_BYTES,
            f,
        );
    }
    (r, l)
}

pub struct Graph {
    exec: sys::CUgraphExec,
    graph: sys::CUgraph,
}

unsafe impl Send for Graph {}

impl Graph {
    pub fn capture(stream: sys::CUstream, f: impl FnOnce() -> Result<()>) -> Result<Graph> {
        check(
            unsafe {
                sys::cuStreamBeginCapture_v2(
                    stream,
                    sys::CUstreamCaptureMode_enum_CU_STREAM_CAPTURE_MODE_THREAD_LOCAL,
                )
            },
            "begin capture",
        )?;
        let r = f();
        let mut graph: sys::CUgraph = std::ptr::null_mut();
        check(unsafe { sys::cuStreamEndCapture(stream, &mut graph) }, "end capture")?;
        r?;
        let mut exec: sys::CUgraphExec = std::ptr::null_mut();
        check(unsafe { sys::cuGraphInstantiateWithFlags(&mut exec, graph, 0) }, "instantiate")?;
        Ok(Graph { exec, graph })
    }

    pub fn launch(&self, stream: sys::CUstream) -> Result<()> {
        check(unsafe { sys::cuGraphLaunch(self.exec, stream) }, "cuGraphLaunch")
    }
}

impl Drop for Graph {
    fn drop(&mut self) {
        unsafe {
            sys::cuGraphExecDestroy(self.exec);
            sys::cuGraphDestroy(self.graph);
        }
    }
}
