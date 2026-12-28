from urllib.request import urlopen
import json,pandas as pd,concurrent.futures
p='paad_cptac_2021_protein_quantification'
def fetch(g):
 def get(path):
  with urlopen('https://www.cbioportal.org/api/'+path,timeout=45) as f:return json.load(f)
 i=get('genes/'+g)['entrezGeneId']
 a=get('molecular-profiles/'+p+'/molecular-data?sampleListId='+p+'&entrezGeneId='+str(i))
 print(g,len(a),flush=True)
 return [(g,r['patientId'],r['sampleId'],r['value']) for r in a]
with concurrent.futures.ThreadPoolExecutor(4) as pool:
 rows=sum(pool.map(fetch,'SPP1 B2M CD74 IFI44L CXCL6 SLCO2A1 CXCL11 CXCL10 FOSL1'.split()),[])
pd.DataFrame(rows,columns=['gene','id','sample','value']).to_csv('input/protein.csv',index=False)
