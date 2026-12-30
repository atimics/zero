from internal import *

def author(path):
    poet=load(path,path)
    poet.revise=Reader(path/'inner4.json').revise
    return poet

if __name__=='__main__':
    path=Path(sys.argv[1])
    row=json.loads((ROOT/'composition/case.jsonl').read_text())
    result=play(author(path),row)
    (path/'books100.json').write_text(json.dumps(result,indent=1)+'\n')
    display(result)
