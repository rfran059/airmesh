"""Shared Win32 ctypes prototypes and small security helpers.

One definition per Win32 entry point: every call in airmesh goes through the
prototypes below so handles are declared ``HANDLE = c_void_p`` (64-bit safe,
never truncated to a 32-bit int) and each argument list is checked by ctypes
instead of relying on default int conversion.  The module imports cleanly on
any platform; the DLLs are only loaded when a helper is called.
"""

from __future__ import annotations

import ctypes as _ct
from ctypes import wintypes as _wt

HANDLE = _ct.c_void_p
DWORD = _wt.DWORD
BOOL = _wt.BOOL

INVALID_HANDLE_VALUE = _ct.c_void_p(-1).value
ERROR_FILE_NOT_FOUND = 2
ERROR_PATH_NOT_FOUND = 3
ERROR_ACCESS_DENIED = 5
ERROR_FILE_EXISTS = 80

READ_CONTROL = 0x00020000
DELETE = 0x00010000
GENERIC_READ = 0x80000000
GENERIC_READ_WRITE = 0xC0000000
FILE_SHARE_READ = 0x1
FILE_SHARE_READ_WRITE = 0x3
FILE_SHARE_DELETE = 0x4
CREATE_NEW = 1
OPEN_EXISTING = 3
FILE_ATTRIBUTE_DIRECTORY = 0x10
FILE_ATTRIBUTE_REPARSE_POINT = 0x400
FILE_FLAG_OPEN_REPARSE_POINT = 0x00200000
SE_FILE_OBJECT = 1
OWNER_SECURITY_INFORMATION = 0x00000001
DACL_SECURITY_INFORMATION = 0x00000004
FILE_DISPOSITION_INFO_CLASS = 4


class BY_HANDLE_FILE_INFORMATION(_ct.Structure):
    """File attributes, times, volume, size, link count and file index."""

    _fields_ = [("dwFileAttributes", DWORD),
                ("ftCreationTime", _wt.FILETIME),
                ("ftLastAccessTime", _wt.FILETIME),
                ("ftLastWriteTime", _wt.FILETIME),
                ("dwVolumeSerialNumber", DWORD),
                ("nFileSizeHigh", DWORD),
                ("nFileSizeLow", DWORD),
                ("nNumberOfLinks", DWORD),
                ("nFileIndexHigh", DWORD),
                ("nFileIndexLow", DWORD)]


# Historical short name used across the launcher.
BY_HANDLE = BY_HANDLE_FILE_INFORMATION


def _declare(lib, name, restype, argtypes):
    """Set restype/argtypes on ``lib.<name>`` when that entry exists.

    Tolerant of test doubles that provide only a subset of the DLL surface.
    """
    fn = getattr(lib, name, None)
    if fn is None:
        return
    try:
        fn.restype = restype
        fn.argtypes = argtypes
    except (AttributeError, TypeError):
        pass


def _install_kernel32(lib):
    """Declare the kernel32 prototypes on ``lib`` (idempotent)."""
    _declare(lib, "CreateFileW", HANDLE,
             [_wt.LPCWSTR, DWORD, DWORD, _ct.c_void_p, DWORD, DWORD, HANDLE])
    _declare(lib, "ReadFile", BOOL,
             [HANDLE, _ct.c_void_p, DWORD, _ct.POINTER(DWORD), _ct.c_void_p])
    _declare(lib, "GetFileInformationByHandle", BOOL,
             [HANDLE, _ct.POINTER(BY_HANDLE_FILE_INFORMATION)])
    _declare(lib, "CloseHandle", BOOL, [HANDLE])
    _declare(lib, "LocalFree", _ct.c_void_p, [_ct.c_void_p])
    _declare(lib, "GetFileAttributesW", DWORD, [_wt.LPCWSTR])
    _declare(lib, "SetFileInformationByHandle", BOOL,
             [HANDLE, _ct.c_int, _ct.c_void_p, DWORD])
    return lib


def _install_advapi32(lib):
    """Declare the advapi32 prototypes on ``lib`` (idempotent)."""
    psid_ptr = _ct.POINTER(_ct.c_void_p)
    _declare(lib, "GetSecurityInfo", DWORD,
             [HANDLE, _ct.c_int, DWORD, psid_ptr, psid_ptr, psid_ptr,
              psid_ptr, psid_ptr])
    _declare(lib, "GetNamedSecurityInfoW", DWORD,
             [_wt.LPCWSTR, _ct.c_int, DWORD, psid_ptr, psid_ptr, psid_ptr,
              psid_ptr, psid_ptr])
    _declare(lib, "ConvertSidToStringSidW", BOOL,
             [_ct.c_void_p, _ct.POINTER(_wt.LPWSTR)])
    _declare(lib, "ConvertSecurityDescriptorToStringSecurityDescriptorW", BOOL,
             [_ct.c_void_p, DWORD, DWORD, _ct.POINTER(_wt.LPWSTR),
              _ct.POINTER(DWORD)])
    return lib


def kernel32():
    """kernel32 with the shared prototypes declared (fresh load per call)."""
    return _install_kernel32(_ct.WinDLL("kernel32", use_last_error=True))


def advapi32():
    """advapi32 with the shared prototypes declared."""
    windll = getattr(_ct, "windll", None)
    if windll is not None:
        lib = windll.advapi32
    else:
        lib = _ct.WinDLL("advapi32", use_last_error=True)
    return _install_advapi32(lib)


def close_handle(handle) -> bool:
    """CloseHandle that never raises.

    Close failures are reported as False, never raised: a ``finally`` cleanup
    must not replace the exception (or the successful result) in flight.
    """
    if not handle:
        return True
    try:
        return bool(kernel32().CloseHandle(handle))
    except Exception:
        return False


def local_free(ptr) -> None:
    """LocalFree that never raises (descriptor memory is handle-owned)."""
    if not ptr:
        return
    try:
        kernel32().LocalFree(ptr)
    except Exception:
        pass


def hmac_hex(secret: str, message: str) -> str:
    """HMAC-SHA256 hex digest shared by the API server and the launcher."""
    import hmac as _hmac
    return _hmac.new(secret.encode(), message.encode(), "sha256").hexdigest()
