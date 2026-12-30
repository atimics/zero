from voices import *
from io import StringIO
from contextlib import redirect_stdout

def compare(base,path):
    m=json.load(gzip.open(base/'tomorrow.gz'))
    outputs={}
    for name,read,lost in [('normal',True,False),('unread',False,False),('copies_lost',True,True)]:
        with redirect_stdout(StringIO()) as stream:
            games=performance(m,restore_minds(path/'mind8.npz'),path,read,lost)
        outputs[name]=stream.getvalue().splitlines()
        if name=='normal':
            assert stream.getvalue()==Path(__file__).with_name('first97.txt').read_text()
            (path/'meetings97.json').write_text(json.dumps(games,indent=1)+'\n')
        if name=='unread':
            assert stream.getvalue()==(ROOT/'dialects/first96.txt').read_text()
    return outputs

if __name__=='__main__':
    print(json.dumps(compare(*map(Path,sys.argv[1:])),indent=2))
