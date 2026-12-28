"""Add per-structure agreement across all packaged patients to cases.json, so each organ card can show
whether this patient's disagreement is typical for that structure or unusual."""
import json,sys,os
app=sys.argv[1];C=json.load(open(f'{app}/cases.json'));per={}
for c in C:
    m=json.load(open(f"{app}/{c['file']}"))
    for x in m['structures']:
        a=x.get('agreement')
        if a and a.get('cads_found') and a.get('grade')!='numbering':  # numbering swaps are not shape disagreement
            per.setdefault(x['label'],[]).append([c['id'],a['dice'],a['gap95_mm']])
for c in C: c['cohort_n']=len(C)
json.dump(C,open(f'{app}/cases.json','w'),indent=1)
json.dump(per,open(f'{app}/cohort.json','w'),separators=(',',':'))
print(len(per),'structures across',len(C),'patients')
