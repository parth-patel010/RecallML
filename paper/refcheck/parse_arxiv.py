import xml.etree.ElementTree as ET, json
ns={'a':'http://www.w3.org/2005/Atom','x':'http://arxiv.org/schemas/atom'}
r=ET.parse('arxiv.xml').getroot()
out=[]
for e in r.findall('a:entry',ns):
    i=e.find('a:id',ns).text.split('/abs/')[-1]
    t=' '.join(e.find('a:title',ns).text.split())
    au=[a.find('a:name',ns).text for a in e.findall('a:author',ns)]
    pub=e.find('a:published',ns).text[:10]
    jr=e.find('x:journal_ref',ns); dio=e.find('x:doi',ns)
    out.append(dict(id=i,title=t,authors=au,published=pub,journal_ref=jr.text if jr is not None else None,doi=dio.text if dio is not None else None))
json.dump(out,open('arxiv_meta.json','w'),indent=1)
for o in out: print(o['id'],'|',o['title'][:80],'|',len(o['authors']),'; '.join(o['authors'][:4]),'|',o['published'],'|',o['journal_ref'])
