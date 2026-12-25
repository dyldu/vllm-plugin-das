// SPDX-License-Identifier: Apache-2.0
// CPython 3.12 uses its arena API for 32 KiB interpreter data-stack chunks.
// Retain up to 8 chunks in this worker. Every pointer comes from the same
// original allocator. No malloc interposition, device allocation or global IPC.
#define PY_SSIZE_T_CLEAN
#include <Python.h>
#include <stdatomic.h>
#include <string.h>

#if PY_VERSION_HEX < 0x030c0000 || PY_VERSION_HEX >= 0x030d0000
#error "HY4 PCP arena reuse is qualified only on standard CPython 3.12"
#endif

// Optional second bank for 1 MiB arenas. CPython's 64-bit object pool
// and a large data stack may request the same size through this API.
// Pointer ownership is never transferred between size classes.
enum { SMALL_CAP = 8, DEFAULT_LARGE_CAP = 4, MAX_LARGE_CAP = 96 };
typedef struct {
    size_t size, capacity;
    _Atomic(void *) slots[MAX_LARGE_CAP];
    _Atomic unsigned long long requests, hits, returns, released;
} Bank;
static Bank small = {.size = 32768, .capacity = SMALL_CAP};
static Bank large = {.size = 1048576, .capacity = DEFAULT_LARGE_CAP};
static PyObjectArenaAllocator parent;
static _Atomic int enabled;
static _Atomic int use_large;
static int installed;

static Bank *select_bank(size_t n) {
    if (!atomic_load(&enabled)) return NULL;
    if (n == small.size) return &small;
    if (n == large.size && atomic_load(&use_large)) return &large;
    return NULL;
}

static void *acquire(void *context, size_t n) {
    (void)context;
    Bank *b = select_bank(n);
    if (b) {
        atomic_fetch_add(&b->requests, 1);
        for (size_t i = 0; i < b->capacity; ++i) {
            void *p = atomic_exchange(&b->slots[i], NULL);
            if (p != NULL) {
                atomic_fetch_add(&b->hits, 1);
                return memset(p, 0, n);
            }
        }
    }
    return parent.alloc(parent.ctx, n);
}

static void drain_one(Bank *b, size_t i) {
    void *p = atomic_exchange(&b->slots[i], NULL);
    if (p != NULL) {
        parent.free(parent.ctx, p, b->size);
        atomic_fetch_add(&b->released, 1);
    }
}

static void drain(Bank *b) {
    for (size_t i = 0; i < b->capacity; ++i) drain_one(b, i);
}

static void release(void *context, void *p, size_t n) {
    (void)context;
    Bank *b = select_bank(n);
    if (p != NULL && b) {
        for (size_t i = 0; i < b->capacity; ++i) {
            void *expected = NULL;
            if (atomic_compare_exchange_strong(&b->slots[i], &expected, p)) {
                atomic_fetch_add(&b->returns, 1);
                // A concurrent disable may have drained this slot while
                // publishing the block. Atomic exchange has a single owner.
                if (select_bank(n) != b) drain_one(b, i);
                return;
            }
        }
    }
    parent.free(parent.ctx, p, n);
}

static PyObject *configure(PyObject *self, PyObject *value) {
    if (!PyBool_Check(value)) {
        PyErr_SetString(PyExc_TypeError, "expected a bool");
        return NULL;
    }
    if (value == Py_True && !installed) {
        if (!atomic_is_lock_free(&small.slots[0]) || !atomic_is_lock_free(&small.requests)) {
            PyErr_SetString(PyExc_RuntimeError, "lock-free atomics required");
            return NULL;
        }
        PyObject_GetArenaAllocator(&parent);
        if (!parent.alloc || !parent.free || parent.alloc == acquire) {
            PyErr_SetString(PyExc_RuntimeError, "incompatible CPython arena allocator");
            return NULL;
        }
        PyObjectArenaAllocator wrapper = {NULL, acquire, release};
        PyObject_SetArenaAllocator(&wrapper);
        installed = 1;
    }
    atomic_store(&enabled, value == Py_True);
    if (value == Py_False) {
        drain(&small);
        drain(&large);
    }
    Py_RETURN_NONE;
}

// Set the bound before the allocator is installed. 256K prompt token lists
// transiently require multiple 1 MiB arenas in each producer. No eager
// allocation. The reserve contains only blocks actually returned by Python.
static PyObject *large_capacity(PyObject *self, PyObject *value) {
    if (!PyLong_CheckExact(value)) {
        PyErr_SetString(PyExc_TypeError, "expected an integer arena count");
        return NULL;
    }
    long count = PyLong_AsLong(value);
    if (PyErr_Occurred()) return NULL;
    if (count != DEFAULT_LARGE_CAP && count != MAX_LARGE_CAP) {
        PyErr_SetString(PyExc_ValueError, "1 MiB arena count must be 4 or 96");
        return NULL;
    }
    if (installed && (size_t)count != large.capacity) {
        PyErr_SetString(PyExc_RuntimeError, "set 1 MiB capacity before arena activation");
        return NULL;
    }
    if (!installed) large.capacity = (size_t)count;
    Py_RETURN_NONE;
}

static PyObject *enable_large(PyObject *self, PyObject *value) {
    if (!PyBool_Check(value)) {
        PyErr_SetString(PyExc_TypeError, "expected a bool");
        return NULL;
    }
    atomic_store(&use_large, value == Py_True);
    if (value == Py_False) drain(&large);
    Py_RETURN_NONE;
}

static int stored(Bank *b) {
    int n = 0;
    for (size_t i = 0; i < b->capacity; ++i)
        n += atomic_load(&b->slots[i]) != NULL;
    return n;
}

static PyObject *stats(PyObject *self, PyObject *ignored) {
    return Py_BuildValue("{s:i,s:K,s:K,s:K,s:K,s:i,s:i,s:K,s:K,s:K,s:K,s:i,s:i}",
                         "enabled", atomic_load(&enabled),
                         "alloc32", atomic_load(&small.requests),
                         "reused", atomic_load(&small.hits),
                         "returned", atomic_load(&small.returns),
                         "released", atomic_load(&small.released),
                         "slots", stored(&small),
                         "large_enabled", atomic_load(&use_large) && atomic_load(&enabled),
                         "alloc1m", atomic_load(&large.requests),
                         "reused1m", atomic_load(&large.hits),
                         "returned1m", atomic_load(&large.returns),
                         "released1m", atomic_load(&large.released),
                         "slots1m", stored(&large),
                         "capacity1m", (int)large.capacity);
}

static PyMethodDef methods[] = {
    {"large_capacity", large_capacity, METH_O, "Select 4 or 96 MiB before activation."},
    {"enable_large", enable_large, METH_O, "Control the separate 1 MiB bank."},
    {"enable", configure, METH_O, "Toggle bounded reuse in this interpreter process."},
    {"stats", stats, METH_NOARGS, "Read the worker's arena reuse counters."},
    {NULL, NULL, 0, NULL}
};
static struct PyModuleDef module = {
    PyModuleDef_HEAD_INIT, "_hy4_pcp_arena", NULL, -1, methods
};
PyMODINIT_FUNC PyInit__hy4_pcp_arena(void) { return PyModule_Create(&module); }
