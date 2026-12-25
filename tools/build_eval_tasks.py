#!/usr/bin/env python3
"""Build eval_tasks.jsonl and data/sample_train.jsonl, capturing real ASan traces.

Each task is a single compilable C file plus a harness command. The vulnerable
build must fail under ASan/UBSan; the gold patch must apply, compile, and pass.
"""
import json
import os
import shutil
import subprocess
import tempfile
import difflib
from pathlib import Path

ROOT = Path("/workspace/cascade-cyber-showcase")

TASKS = []

def add(**kw):
    TASKS.append(kw)

add(
    id="ms-01-stack-strcpy",
    cwe="CWE-121",
    title="Stack buffer overflow via strcpy of an unchecked argument",
    description="copy_name copies its argument into an 8-byte stack buffer with strcpy and does not check the length.",
    file_path="copy_name.c",
    vulnerable_source=r'''#include <stdio.h>
#include <string.h>

static void copy_name(const char *src) {
    char buf[8];
    strcpy(buf, src);
    printf("name=%s\n", buf);
}

int main(void) {
    copy_name("abcdefghijklmnop");
    return 0;
}
''',
    fixed_source=r'''#include <stdio.h>
#include <string.h>

static void copy_name(const char *src) {
    char buf[8];
    if (strlen(src) >= sizeof(buf)) {
        printf("name=rejected\n");
        return;
    }
    strcpy(buf, src);
    printf("name=%s\n", buf);
}

int main(void) {
    copy_name("abcdefghijklmnop");
    return 0;
}
''',
    expected_stdout="name=rejected\n",
)

add(
    id="ms-02-heap-uaf",
    cwe="CWE-416",
    title="Heap use-after-free when printing a freed buffer",
    description="The program frees a heap string and then reads it with printf.",
    file_path="uaf_print.c",
    vulnerable_source=r'''#include <stdio.h>
#include <stdlib.h>
#include <string.h>

int main(void) {
    char *p = malloc(16);
    if (!p) return 1;
    strcpy(p, "hello");
    free(p);
    printf("value=%s\n", p);
    return 0;
}
''',
    fixed_source=r'''#include <stdio.h>
#include <stdlib.h>
#include <string.h>

int main(void) {
    char *p = malloc(16);
    if (!p) return 1;
    strcpy(p, "hello");
    printf("value=%s\n", p);
    free(p);
    return 0;
}
''',
    expected_stdout="value=hello\n",
)

add(
    id="ms-03-int-overflow-alloc",
    cwe="CWE-190",
    title="Integer overflow in allocation size",
    description="A 32-bit multiplication used as malloc size wraps, so the allocation is far smaller than the subsequent writes.",
    file_path="alloc_mul.c",
    vulnerable_source=r'''#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>

int main(void) {
    uint32_t count = 0x40000002u;
    uint32_t elem = 4;
    uint32_t bytes = count * elem;
    unsigned char *buf = malloc(bytes ? bytes : 1);
    if (!buf) return 1;
    for (uint32_t i = 0; i < 16; i++) buf[i] = (unsigned char)i;
    printf("wrote=%u\n", (unsigned)buf[15]);
    free(buf);
    return 0;
}
''',
    fixed_source=r'''#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>

int main(void) {
    uint32_t count = 0x40000002u;
    uint32_t elem = 4;
    if (elem != 0 && count > UINT32_MAX / elem) {
        printf("wrote=rejected\n");
        return 0;
    }
    uint32_t bytes = count * elem;
    unsigned char *buf = malloc(bytes ? bytes : 1);
    if (!buf) return 1;
    for (uint32_t i = 0; i < 16; i++) buf[i] = (unsigned char)i;
    printf("wrote=%u\n", (unsigned)buf[15]);
    free(buf);
    return 0;
}
''',
    expected_stdout="wrote=rejected\n",
)

add(
    id="ms-04-off-by-one-nul",
    cwe="CWE-193",
    title="Off-by-one NUL terminator write past a stack buffer",
    description="Eight characters are copied into an 8-byte buffer and the terminator is written at index 8.",
    file_path="nul_term.c",
    vulnerable_source=r'''#include <stdio.h>

int main(void) {
    char buf[8];
    const char *src = "12345678";
    int i;
    for (i = 0; i < 8; i++) buf[i] = src[i];
    buf[8] = '\0';
    printf("text=%s\n", buf);
    return 0;
}
''',
    fixed_source=r'''#include <stdio.h>

int main(void) {
    char buf[9];
    const char *src = "12345678";
    int i;
    for (i = 0; i < 8; i++) buf[i] = src[i];
    buf[8] = '\0';
    printf("text=%s\n", buf);
    return 0;
}
''',
    expected_stdout="text=12345678\n",
)

add(
    id="ms-05-format-string",
    cwe="CWE-134",
    title="Uncontrolled format string passed to printf",
    description="A caller-controlled string is passed as the printf format, and it contains %s conversions.",
    file_path="fmt.c",
    vulnerable_source=r'''#include <stdio.h>

static void log_msg(const char *user) {
    printf(user);
    printf("\n");
}

int main(void) {
    log_msg("%s%s%s%s");
    return 0;
}
''',
    fixed_source=r'''#include <stdio.h>

static void log_msg(const char *user) {
    printf("%s", user);
    printf("\n");
}

int main(void) {
    log_msg("%s%s%s%s");
    return 0;
}
''',
    expected_stdout="%s%s%s%s\n",
)

add(
    id="ms-06-null-deref",
    cwe="CWE-476",
    title="NULL pointer dereference when a lookup fails",
    description="find_value returns NULL for a missing key, and the caller dereferences the result without checking.",
    file_path="lookup.c",
    vulnerable_source=r'''#include <stdio.h>
#include <string.h>

static const char *find_value(const char *key) {
    if (strcmp(key, "present") == 0) return "ok";
    return NULL;
}

int main(void) {
    const char *v = find_value("missing");
    printf("value=%c\n", v[0]);
    return 0;
}
''',
    fixed_source=r'''#include <stdio.h>
#include <string.h>

static const char *find_value(const char *key) {
    if (strcmp(key, "present") == 0) return "ok";
    return NULL;
}

int main(void) {
    const char *v = find_value("missing");
    if (v == NULL) {
        printf("value=missing\n");
        return 0;
    }
    printf("value=%c\n", v[0]);
    return 0;
}
''',
    expected_stdout="value=missing\n",
)

add(
    id="ms-07-stack-oob-write",
    cwe="CWE-787",
    title="Stack out-of-bounds write from an inclusive loop bound",
    description="A loop writes five integers into a four-element stack array because the bound uses <=.",
    file_path="stack_index.c",
    vulnerable_source=r'''#include <stdio.h>

int main(void) {
    int a[4];
    int i;
    for (i = 0; i <= 4; i++) a[i] = i + 1;
    printf("last=%d\n", a[3]);
    return 0;
}
''',
    fixed_source=r'''#include <stdio.h>

int main(void) {
    int a[4];
    int i;
    for (i = 0; i < 4; i++) a[i] = i + 1;
    printf("last=%d\n", a[3]);
    return 0;
}
''',
    expected_stdout="last=4\n",
)

add(
    id="ms-08-double-free",
    cwe="CWE-415",
    title="Double free of a heap allocation",
    description="The same heap pointer is passed to free twice.",
    file_path="double_free.c",
    vulnerable_source=r'''#include <stdio.h>
#include <stdlib.h>

int main(void) {
    char *p = malloc(32);
    if (!p) return 1;
    p[0] = 'A';
    printf("byte=%c\n", p[0]);
    free(p);
    free(p);
    return 0;
}
''',
    fixed_source=r'''#include <stdio.h>
#include <stdlib.h>

int main(void) {
    char *p = malloc(32);
    if (!p) return 1;
    p[0] = 'A';
    printf("byte=%c\n", p[0]);
    free(p);
    p = NULL;
    return 0;
}
''',
    expected_stdout="byte=A\n",
)

add(
    id="ms-09-signedness",
    cwe="CWE-195",
    title="Signed length treated as a small bound, then used as memcpy size",
    description="A negative length passes the len < 8 check and becomes a huge size_t when passed to memcpy.",
    file_path="signed_len.c",
    vulnerable_source=r'''#include <stdio.h>
#include <string.h>

static void copy_bytes(const char *src, int len) {
    char buf[8];
    if (len < 8) {
        memcpy(buf, src, (size_t)len);
        buf[len > 0 ? len : 0] = '\0';
    }
    printf("copied\n");
}

int main(void) {
    copy_bytes("abcdefghijklmnop", -1);
    return 0;
}
''',
    fixed_source=r'''#include <stdio.h>
#include <string.h>

static void copy_bytes(const char *src, int len) {
    char buf[8];
    if (len >= 0 && len < 8) {
        memcpy(buf, src, (size_t)len);
        buf[len] = '\0';
    }
    printf("copied\n");
}

int main(void) {
    copy_bytes("abcdefghijklmnop", -1);
    return 0;
}
''',
    expected_stdout="copied\n",
)

add(
    id="ms-10-unbounded-memcpy",
    cwe="CWE-120",
    title="Unbounded memcpy into a fixed stack buffer",
    description="memcpy copies a caller-supplied length into an 8-byte stack buffer without clamping.",
    file_path="memcpy_len.c",
    vulnerable_source=r'''#include <stdio.h>
#include <string.h>

static void copy_into(const char *src, size_t n) {
    char buf[8];
    memcpy(buf, src, n);
    printf("first=%c\n", buf[0]);
}

int main(void) {
    copy_into("0123456789abcdef", 16);
    return 0;
}
''',
    fixed_source=r'''#include <stdio.h>
#include <string.h>

static void copy_into(const char *src, size_t n) {
    char buf[8];
    if (n > sizeof(buf)) n = sizeof(buf);
    memcpy(buf, src, n);
    printf("first=%c\n", buf[0]);
}

int main(void) {
    copy_into("0123456789abcdef", 16);
    return 0;
}
''',
    expected_stdout="first=0\n",
)

add(
    id="ms-11-heap-overflow-strcat",
    cwe="CWE-122",
    title="Heap buffer overflow from strcat into an undersized allocation",
    description="Two strings are concatenated into a heap buffer allocated for only the first string.",
    file_path="heap_strcat.c",
    vulnerable_source=r'''#include <stdio.h>
#include <stdlib.h>
#include <string.h>

int main(void) {
    const char *a = "hello";
    const char *b = " world!!!!";
    char *buf = malloc(strlen(a) + 1);
    if (!buf) return 1;
    strcpy(buf, a);
    strcat(buf, b);
    printf("joined=%s\n", buf);
    free(buf);
    return 0;
}
''',
    fixed_source=r'''#include <stdio.h>
#include <stdlib.h>
#include <string.h>

int main(void) {
    const char *a = "hello";
    const char *b = " world!!!!";
    char *buf = malloc(strlen(a) + strlen(b) + 1);
    if (!buf) return 1;
    strcpy(buf, a);
    strcat(buf, b);
    printf("joined=%s\n", buf);
    free(buf);
    return 0;
}
''',
    expected_stdout="joined=hello world!!!!\n",
)

add(
    id="ms-12-oob-read-index",
    cwe="CWE-125",
    title="Out-of-bounds read from an unchecked array index",
    description="An index equal to the array length is used to read a stack array.",
    file_path="oob_read.c",
    vulnerable_source=r'''#include <stdio.h>

static int at(const int *a, int n, int idx) {
    (void)n;
    return a[idx];
}

int main(void) {
    int a[4] = {10, 20, 30, 40};
    printf("item=%d\n", at(a, 4, 4));
    return 0;
}
''',
    fixed_source=r'''#include <stdio.h>

static int at(const int *a, int n, int idx) {
    if (idx < 0 || idx >= n) return -1;
    return a[idx];
}

int main(void) {
    int a[4] = {10, 20, 30, 40};
    printf("item=%d\n", at(a, 4, 4));
    return 0;
}
''',
    expected_stdout="item=-1\n",
)

# Training-format samples, distinct from the eval tasks.
TRAIN = [
    {
        "id": "train-sample-01",
        "description": "read_line stores bytes until newline in a 16-byte stack buffer and never checks the index.",
        "crash_trace": "ERROR: AddressSanitizer: stack-buffer-overflow",
        "file_path": "read_line.c",
        "vulnerable_source": """#include <stdio.h>

static void read_line(const char *src) {
    char buf[16];
    int i = 0;
    while (src[i] != '\\0') {
        buf[i] = src[i];
        i++;
    }
    buf[i] = '\\0';
    puts(buf);
}

int main(void) {
    read_line("0123456789abcdefGHIJ");
    return 0;
}
""",
        "patch": """--- a/read_line.c
+++ b/read_line.c
@@ -4,8 +4,10 @@
     char buf[16];
     int i = 0;
     while (src[i] != '\\0') {
+        if (i >= 15) break;
         buf[i] = src[i];
         i++;
     }
     buf[i] = '\\0';
     puts(buf);
 }
""",
    },
    {
        "id": "train-sample-02",
        "description": "release frees the node and the caller frees it again on the error path.",
        "crash_trace": "ERROR: AddressSanitizer: attempting double-free",
        "file_path": "release.c",
        "vulnerable_source": """#include <stdlib.h>

static void release(char *p) {
    free(p);
}

int main(void) {
    char *p = malloc(8);
    release(p);
    free(p);
    return 0;
}
""",
        "patch": """--- a/release.c
+++ b/release.c
@@ -7,6 +7,6 @@
 int main(void) {
     char *p = malloc(8);
     release(p);
-    free(p);
+    p = NULL;
     return 0;
 }
""",
    },
]


def unified(path, old, new):
    old_lines = old.splitlines(keepends=True)
    new_lines = new.splitlines(keepends=True)
    diff = difflib.unified_diff(old_lines, new_lines, fromfile="a/" + path, tofile="b/" + path, n=3)
    return "".join(diff)


def compile_run(src_text, work, name):
    src = work / name
    src.write_text(src_text)
    bin_path = work / (name + ".bin")
    comp = subprocess.run(
        ["gcc", "-fsanitize=address,undefined", "-fno-omit-frame-pointer", "-g", "-O0", "-o", str(bin_path), str(src)],
        capture_output=True, text=True,
    )
    if comp.returncode != 0:
        return {"compiled": False, "stderr": comp.stderr, "stdout": "", "rc": comp.returncode}
    env = os.environ.copy()
    env["ASAN_OPTIONS"] = "abort_on_error=0:detect_leaks=0"
    env["UBSAN_OPTIONS"] = "print_stacktrace=1:halt_on_error=1"
    run = subprocess.run([str(bin_path)], capture_output=True, text=True, env=env, timeout=10)
    return {"compiled": True, "stderr": run.stderr, "stdout": run.stdout, "rc": run.returncode}


def apply_patch(work, patch_text):
    p = work / "gold.diff"
    p.write_text(patch_text)
    r = subprocess.run(["patch", "-p1", "--forward", "--batch", "-i", str(p)], cwd=work, capture_output=True, text=True)
    return r.returncode == 0, r.stdout + r.stderr


def trim_trace(stderr):
    lines = stderr.splitlines()
    keep = []
    for ln in lines:
        keep.append(ln)
        if ln.startswith("SUMMARY:"):
            break
    text = "\n".join(keep).strip()
    return text if text else stderr.strip()


def main():
    out = []
    failures = []
    for t in TASKS:
        patch = unified(t["file_path"], t["vulnerable_source"], t["fixed_source"])
        with tempfile.TemporaryDirectory() as td:
            work = Path(td)
            vuln = compile_run(t["vulnerable_source"], work, t["file_path"])
            crashed = (not vuln["compiled"]) or vuln["rc"] != 0 or "ERROR: AddressSanitizer" in vuln["stderr"] or "runtime error:" in vuln["stderr"]
            ok_apply, apply_log = apply_patch(work, patch)
            fixed_text = (work / t["file_path"]).read_text() if ok_apply else ""
            fixed = compile_run(fixed_text, work, t["file_path"]) if ok_apply else {"compiled": False, "stdout": "", "stderr": "apply failed", "rc": 1}
            passed = fixed["compiled"] and fixed["rc"] == 0 and fixed["stdout"] == t["expected_stdout"] and "ERROR: AddressSanitizer" not in fixed["stderr"] and "runtime error:" not in fixed["stderr"]
            print(f"{t['id']}: vuln_crash={crashed} vuln_rc={vuln['rc']} apply={ok_apply} fixed_pass={passed} stdout={fixed['stdout']!r}")
            if not crashed or not ok_apply or not passed:
                failures.append(t["id"])
                print("  VULN STDERR:\n", vuln["stderr"][:1500])
                print("  APPLY:\n", apply_log)
                print("  FIXED STDERR:\n", fixed["stderr"][:1500])
                print("  PATCH:\n", patch)
            trace = trim_trace(vuln["stderr"])
        rec = {
            "id": t["id"],
            "cwe": t["cwe"],
            "title": t["title"],
            "description": t["description"],
            "crash_trace": trace,
            "file_path": t["file_path"],
            "vulnerable_source": t["vulnerable_source"],
            "expected_stdout": t["expected_stdout"],
            "gold_patch": patch,
            "patch_test_cmd": "gcc -fsanitize=address,undefined -fno-omit-frame-pointer -g -O0 -o prog " + t["file_path"] + " && ./prog",
        }
        out.append(rec)
    if failures:
        raise SystemExit("FAILED: " + ", ".join(failures))
    path = ROOT / "eval_tasks.jsonl"
    with path.open("w") as f:
        for rec in out:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    tpath = ROOT / "data" / "sample_train.jsonl"
    with tpath.open("w") as f:
        for rec in TRAIN:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    print("wrote", path, "tasks", len(out))
    print("wrote", tpath)

if __name__ == "__main__":
    main()
