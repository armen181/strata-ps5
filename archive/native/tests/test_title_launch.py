#!/usr/bin/env python3
"""Launch selection and non-displacement checks using stubbed OS services."""
import json
import os
from pathlib import Path
import subprocess
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
STUBS = r'''
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
struct parameters { uint32_t size,user,options; uint64_t crash,flags; };
static int number(const char* key,int fallback) { const char* v=getenv(key);return v ? atoi(v) : fallback; }
int sceUserServiceInitialize(void* p) { (void)p;return 0; }
int sceUserServiceGetForegroundUser(int* p) { *p=number("USER_ID",41);return number("USER_RC",0); }
int sceUserServiceGetLoginUserIdList(int* p) { p[0]=-1;p[1]=number("USER_ID",42);p[2]=43;p[3]=-1;return number("USER_RC",0); }
uint32_t sceLncUtilGetAppIdOfRunningBigApp(void) { return number("RUNNING",-1); }
int sceLncUtilGetAppTitleId(uint32_t app,char* p) { (void)app;strcpy(p,getenv("TITLE") ? getenv("TITLE") : "PPSA99000");return 0; }
static int launch(const char* method,const char* id,const char** argv,struct parameters* p) {
    if (strcmp(id,"PPSA99584") || argv || p->size!=32 || p->options || p->crash || p->flags) abort();
    printf("called=%s user=%u\n",method,p->user);return number("LAUNCH_RC",0);
}
int sceLncUtilLaunchApp(const char* id,const char** argv,struct parameters* p) { return launch("lnc",id,argv,p); }
int sceSystemServiceLaunchApp(const char* id,const char** argv,struct parameters* p) { return launch("system",id,argv,p); }
'''


class LauncherTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(cls.temp.cleanup)
        base = Path(cls.temp.name)
        (base / "title_config.h").write_text('#define STRATA_TITLE_ID "PPSA99584"\n#define STRATA_TITLE_BUILD_ID "test"\n')
        (base / "stubs.c").write_text(STUBS)
        cls.binaries = []
        for mode in (0, 1):
            output = base / str(mode)
            subprocess.run([os.environ.get("CC", "cc"), "-std=c11", "-O2", "-Wall", "-Wextra", "-Werror",
                            "-DSTRATA_LAUNCH_SYSTEM_SERVICE_LOGIN=" + str(mode), "-I", str(base),
                            str(ROOT / "src/title_launch.c"), str(base / "stubs.c"), "-o", str(output)],
                           check=True, capture_output=True)
            cls.binaries.append(output)

    def run_case(self, mode, **env):
        process = subprocess.run([str(self.binaries[mode])], timeout=3, text=True, capture_output=True,
                                 env=dict(os.environ, **{k: str(v) for k, v in env.items()}))
        frame = process.stdout.split("STRATA_NATIVE_JSON_BEGIN\n", 1)[1].split("\nSTRATA_NATIVE_JSON_END", 1)[0]
        return process, json.loads(frame)

    def test_method_and_user(self):
        for mode, name, uid in ((0, "lnc", 41), (1, "system", 42)):
            process, report = self.run_case(mode)
            self.assertEqual(process.returncode, 0)
            self.assertEqual(report["user_id"], uid)
            self.assertEqual(process.stdout.count("called="), 1)
            self.assertIn("called=" + name, process.stdout)
            self.assertFalse(report["title_execution_confirmed"])

    def test_another_application_is_preserved(self):
        for mode in (0, 1):
            process, report = self.run_case(mode, RUNNING=123)
            self.assertNotEqual(process.returncode, 0)
            self.assertTrue(report["another_app_running"])
            self.assertFalse(report["launch_called"])
            self.assertNotIn("called=", process.stdout)

    def test_already_running_is_observed(self):
        for mode in (0, 1):
            process, report = self.run_case(mode, RUNNING=123, TITLE="PPSA99584")
            self.assertEqual(process.returncode, 0)
            self.assertTrue(report["already_running"])
            self.assertNotIn("called=", process.stdout)

    def test_missing_user_does_not_launch(self):
        process, report = self.run_case(0, USER_ID=-1)
        self.assertNotEqual(process.returncode, 0)
        self.assertFalse(report["launch_called"])
        self.assertNotIn("called=", process.stdout)

    def test_failed_user_query_does_not_launch(self):
        for mode in (0, 1):
            process, report = self.run_case(mode, USER_RC=-1)
            self.assertNotEqual(process.returncode, 0)
            self.assertFalse(report["launch_called"])
            self.assertNotIn("called=", process.stdout)

    def test_failed_launch_is_not_retried(self):
        for mode in (0, 1):
            process, report = self.run_case(mode, LAUNCH_RC=-17)
            self.assertNotEqual(process.returncode, 0)
            self.assertEqual(report["launch_rc"], -17)
            self.assertEqual(process.stdout.count("called="), 1)


if __name__ == "__main__":
    unittest.main()
