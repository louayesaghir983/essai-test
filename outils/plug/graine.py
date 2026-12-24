# Fixe le hasard juste avant chaque test : graine = crc32(nom du test) + GRAINE (0 par défaut). Mêmes données à chaque série, donc ccache réutilise.
import os,random,zlib,pytest
BASE=int(os.environ.get("GRAINE","0"))
def graine(item): return (zlib.crc32(item.nodeid.split("/")[-1].encode())+BASE*1000003)%(2**31)
@pytest.hookimpl(hookwrapper=True,tryfirst=True)
def pytest_runtest_call(item):
    g=graine(item); random.seed(g)
    try:
        import numpy; numpy.random.seed(g)
        import aidge_core; aidge_core.random.Generator.set_seed(g)
    except ImportError: pass
    r=yield
    if r.excinfo: item.add_report_section("call","graine",f"GRAINE={BASE}, graine du test {g}")
def pytest_terminal_summary(terminalreporter): terminalreporter.write_line(f"graine : crc32(nom) + {BASE}")
