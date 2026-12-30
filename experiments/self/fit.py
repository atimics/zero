from voice import *

if __name__=='__main__':
    path,samples.weather,out=map(Path,sys.argv[1:])
    out.mkdir(exist_ok=True)
    v=Voice(path,training=True)
    for name,start in [('inner',0),('outside',32)]:
        books=list(population(v,range(start,start+32)))
        model=Ranker()
        model.fit(books)
        (out/(name+'.json')).write_text(json.dumps(model.weights,sort_keys=True))
        (out/(name+'-books.json')).write_text(json.dumps(books))
        print(name,len(books),len(model.weights),flush=True)
