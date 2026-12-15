import json,time,sys
json.dump(dict(phase=sys.argv[1],detail=sys.argv[2],updated=time.strftime('%Y-%m-%d %H:%M:%S'),eta=sys.argv[3] if len(sys.argv)>3 else ''),open('status.json','w',encoding='utf-8'),ensure_ascii=False)
