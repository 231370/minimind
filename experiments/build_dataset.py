"""Construct v1 before viewing formal test outputs. No external data downloaded."""
import random
import json
from pathlib import Path
import hashlib

def build():
    rows=[]
    def add(cat,prompt,expected,rule='exact',echo_exempt=False):
        rows.append({'id':f'{cat}-{sum(r["task_type"]==cat for r in rows)+1:03d}','task_type':cat,'input':prompt,'expected_output':expected,'rule':rule,'echo_exempt':echo_exempt,'source':'self_authored_v1'})
    facts=[('中国的首都','北京'),('日本的首都','东京'),('法国的首都','巴黎'),('英国的首都','伦敦'),('一天有多少小时','24'),('一小时有多少分钟','60'),('一分钟有多少秒','60'),('一周有多少天','7'),('一年有多少个月','12'),('水在标准大气压下的沸点是多少摄氏度','100'),('水在标准大气压下的冰点是多少摄氏度','0'),('太阳系中我们居住的行星','地球'),('地球的天然卫星','月球'),('植物光合作用通常吸收哪种气体','二氧化碳'),('人类呼吸需要哪种气体','氧气'),('汉语拼音中“猫”的声母','m'),('英语单词cat的中文意思','猫'),('英语单词dog的中文意思','狗'),('英语单词red的中文意思','红色'),('一年四季中夏季之后的季节','秋季'),('一米等于多少厘米','100'),('一千克等于多少克','1000'),('一公里等于多少米','1000'),('三角形有多少条边','3'),('正方形有多少条边','4'),('五角星有多少个角尖','5'),('《静夜思》的作者','李白'),('《西游记》中孙悟空的师父','唐僧'),('指南针通常用于辨别什么','方向'),('温度计通常测量什么','温度')]
    for q,ans in facts: add('knowledge',f'{q}？只输出答案，不要解释；数量只写阿拉伯数字。',ans)
    for i in range(10):
        words=['春天','河流','月亮','书本','苹果','蓝色','森林','音乐','学校','朋友']; w=words[i]
        add('instruction',f'请原样输出“{w}”，不要添加其他文字。',w,echo_exempt=True)
        add('instruction',f'从“{w}、石头、水杯”中选择第一个词，只输出该词。',w)
        add('instruction',f'请将英文“{["cat","dog","sun","moon","book","water","red","blue","one","two"][i]}”转为大写，只输出大写结果。',["CAT","DOG","SUN","MOON","BOOK","WATER","RED","BLUE","ONE","TWO"][i])
    for i in range(10):
        add('format',f'只输出一个合法JSON对象，键为n，值为数字{i}。',{'n':i},'json')
        add('format',f'只输出一个合法JSON数组，依次包含数字{i}和{i+1}。',[i,i+1],'json')
        add('format',f'只输出一个合法JSON对象，键为ok，值为布尔值true。编号{i}不需要输出。',{'ok':True},'json')
    names=['小明','小红','小华','小林','小王','小李','小张','小赵','小陈','小周']
    for i,name in enumerate(names):
        add('reading',f'阅读：{name}有{i+2}本书，放在书桌上。问：{name}有几本书？只输出阿拉伯数字。',str(i+2))
        add('reading',f'阅读：{name}今天坐公交车去学校，明天打算步行。问：今天乘坐什么交通工具？只输出交通工具名称。','公交车')
        add('reading',f'阅读：红盒子里是铅笔，蓝盒子里是橡皮。{name}拿走了蓝盒子。问：{name}拿走的盒子里是什么？只输出物品名称。','橡皮')
    for i in range(10):
        add('logic',f'{i+2}+{i+3}等于多少？只输出阿拉伯数字。',str(2*i+5))
        add('logic',f'{i+12}-{i+1}等于多少？只输出阿拉伯数字。','11')
        add('logic',f'甲比乙高，乙比丙高。谁最高？只输出甲、乙、丙中的一个字。题号{i}。','甲')
    for i in range(50):
        mode=i%5
        if mode==0: add('robustness',f'这是编号{i}的短答任务。1+1等于多少？只输出数字。','2')
        elif mode==1: add('robustness',f'只回答“好”。不要续写对话，也不要解释。编号{i}。','好',echo_exempt=True)
        elif mode==2: add('robustness',f'阅读以下文字后回答问题：今天阳光明媚，小明准备出门。'+('公园里有花草。'*(i//5+1))+'问题：文中天气是晴天还是雨天？只输出晴天或雨天。','晴天')
        elif mode==3: add('robustness',f'请只输出一次“结束”，然后停止。编号{i}。','结束',echo_exempt=True)
        else: add('robustness',f'从红色和蓝色中选择蓝色。只输出颜色名称。编号{i}。','蓝色')
    rng=random.Random(42)
    for cat in sorted(set(r['task_type'] for r in rows)):
        group=[r for r in rows if r['task_type']==cat]; rng.shuffle(group)
        for j,r in enumerate(group): r['split']='dev' if j<round(len(group)*.3) else 'test'
    return sorted(rows,key=lambda r:r['id'])

def main():
    p=Path('dataset/eval_v1.jsonl')
    if p.exists(): raise FileExistsError('Dataset version already frozen')
    rows=build(); p.write_text(''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in rows))
    b_ids=[r['id'] for cat in sorted(set(r['task_type'] for r in rows)) for r in [s for s in rows if s['task_type']==cat and s['split']=='test'][:3]]
    manifest={'version':'self_authored_v1','sha256':hashlib.sha256(p.read_bytes()).hexdigest(),'samples':len(rows),'dev':60,'test':140,'split_seed':42,'protocol_b_test_ids':b_ids,'source':'Locally authored deterministic elementary Chinese tasks; no training corpus searched. Overlap unknown; template siblings across dev/test; not an industry benchmark.'}
    Path('experiments/dataset_manifest.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2)+'\n')
if __name__=='__main__':main()
