#!/usr/bin/env python3
"""Deterministic archive: keep every raw JSON file unchanged inside one zip."""
import argparse
import hashlib
import json
import zipfile
from pathlib import Path

def main():
 p=argparse.ArgumentParser(description=__doc__);p.add_argument("source",type=Path);p.add_argument("destination",type=Path);a=p.parse_args()
 a.destination.mkdir(parents=True,exist_ok=False)
 hashes={}
 with zipfile.ZipFile(a.destination/"evidence.zip","w",compression=zipfile.ZIP_DEFLATED,compresslevel=9) as archive:
  for source in sorted(a.source.glob("*.json")):
   data=source.read_bytes()
   hashes[source.name]=hashlib.sha256(data).hexdigest()
   info=zipfile.ZipInfo(source.name,date_time=(1980,1,1,0,0,0))
   info.compress_type=zipfile.ZIP_DEFLATED
   archive.writestr(info,data,compresslevel=9)
 for name in ("metadata.json","gate.json","verified-summary.json"):
  (a.destination/name).write_bytes((a.source/name).read_bytes())
 (a.destination/"RAW-SHA256.json").write_text(json.dumps(hashes,indent=2)+"\n")
if __name__=="__main__":main()
