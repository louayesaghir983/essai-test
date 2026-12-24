import os,zlib
def pytest_collection_modifyitems(config,items):
    i,n=map(int,os.environ["SHARD"].split("/"))
    items[:]=[t for t in items if zlib.crc32(t.nodeid.encode())%n==i]
