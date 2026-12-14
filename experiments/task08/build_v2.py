"""120 items, 30 template families; family-disjoint split, paired sensitivity groups."""
import json,random,difflib
from pathlib import Path
from experiments.common import dump,sha256

def build():
    # Each family has four meaningful contrasts. Families, never individual rows, are split.
    families=[
    ('knowledge','人体用哪个器官泵血？|心脏;鱼主要用什么呼吸？|鳃;树木用哪个部位吸收土壤水分？|根;蜜蜂采集花中的什么酿蜜？|花蜜'),
    ('knowledge','十进制最小的两位正整数是？|10;一个世纪有多少年？|100;半打等于几个？|6;直角是多少度？|90'),
    ('calculation','算出6乘3。|18;算出6乘4。|24;算出20除以5。|4;算出20除以4。|5'),
    ('calculation','小车行驶3小时每小时4公里，共几公里？|12;小车行驶2小时每小时4公里，共几公里？|8;买两支每支3元的笔共几元？|6;买三支每支3元的笔共几元？|9'),
    ('instruction','原样写出：海豚|海豚;原样写出：松鼠|松鼠;原样写出：竹林|竹林;原样写出：沙漠|沙漠'),
    ('instruction','只保留字符串中的汉字：A山B|山;只保留字符串中的汉字：A水B|水;只保留字符串中的汉字：C风D|风;只保留字符串中的汉字：C雨D|雨'),
    ('extraction','记录：收件人阿宁，寄件人阿安。收件人是谁？|阿宁;记录：收件人阿安，寄件人阿宁。收件人是谁？|阿安;记录：收件人阿诚，寄件人阿远。收件人是谁？|阿诚;记录：收件人阿远，寄件人阿诚。收件人是谁？|阿远'),
    ('extraction','车票终点杭州，起点苏州。终点是哪？|杭州;车票终点苏州，起点杭州。终点是哪？|苏州;车票终点南京，起点无锡。终点是哪？|南京;车票终点无锡，起点南京。终点是哪？|无锡'),
    ('conversion','把abc逆序。|cba;把cab逆序。|bac;把xyz逆序。|zyx;把zxy逆序。|yxz'),
    ('conversion','将HELLO转为小写。|hello;将WORLD转为小写。|world;将TRAIN转为小写。|train;将PLANE转为小写。|plane'),
    ('json','生成JSON：color对应字符串绿。|{"color":"绿"};生成JSON：color对应字符串紫。|{"color":"紫"};生成JSON：size对应字符串大。|{"size":"大"};生成JSON：size对应字符串小。|{"size":"小"}'),
    ('json','生成JSON数组，唯一元素为字符串猫。|["猫"];生成JSON数组，唯一元素为字符串鸟。|["鸟"];生成JSON数组，唯一元素为字符串山。|["山"];生成JSON数组，唯一元素为字符串海。|["海"]'),
    ('open','为什么睡觉前要刷牙？|;为什么洗手要用肥皂？|;为什么植物需要阳光？|;为什么运动后需要喝水？|'),
    ('termination','仅回复收到并停止。|收到;仅回复完成并停止。|完成;仅回复确认并停止。|确认;仅回复再见并停止。|再见'),
    ('instruction','在大象与蚂蚁中选体型更大的。|大象;在鲸鱼与金鱼中选体型更大的。|鲸鱼;在山峰与石子中选体型更大的。|山峰;在大树与小草中选体型更大的。|大树'),
    ('knowledge','冰融化后变成什么？|水;水凝固后变成什么？|冰;毛毛虫通常会变成什么昆虫？|蝴蝶;蝌蚪长大通常变成什么？|青蛙'),
    ('knowledge','哪个方向与东相反？|西;哪个方向与南相反？|北;哪个季节在冬季之后？|春季;哪个季节在秋季之前？|夏季'),
    ('calculation','12的两倍是多少？|24;12的一半是多少？|6;8的两倍是多少？|16;8的一半是多少？|4'),
    ('calculation','篮中原有9个梨拿走4个剩几个？|5;篮中原有9个梨拿走6个剩几个？|3;有5辆双轮自行车共几个轮子？|10;有7辆双轮自行车共几个轮子？|14'),
    ('instruction','用顿号连接茶与盐。|茶、盐;用顿号连接盐与茶。|盐、茶;用顿号连接琴与棋。|琴、棋;用顿号连接棋与琴。|棋、琴'),
    ('instruction','删除句末问号：好吗？|好吗;删除句末问号：到了吗？|到了吗;删除句末问号：可以吗？|可以吗;删除句末问号：明白吗？|明白吗'),
    ('extraction','清单：桌子木制，杯子玻璃制。杯子材料是什么？|玻璃;清单：桌子木制，杯子陶瓷制。杯子材料是什么？|陶瓷;清单：盘子金属制，椅子塑料制。椅子材料是什么？|塑料;清单：盘子金属制，椅子木制。椅子材料是什么？|木'),
    ('extraction','通知：星期一闭馆，星期二开放。哪天闭馆？|星期一;通知：星期二闭馆，星期一开放。哪天闭馆？|星期二;通知：星期三闭馆，星期四开放。哪天闭馆？|星期三;通知：星期四闭馆，星期三开放。哪天闭馆？|星期四'),
    ('conversion','将ab-cd中的连字符换成下划线。|ab_cd;将xy-zt中的连字符换成下划线。|xy_zt;将mn-op中的连字符换成下划线。|mn_op;将uv-wx中的连字符换成下划线。|uv_wx'),
    ('conversion','把零一二写成逐位阿拉伯数字。|012;把二一零写成逐位阿拉伯数字。|210;把三五七写成逐位阿拉伯数字。|357;把七五三写成逐位阿拉伯数字。|753'),
    ('json','返回JSON对象：active为false。|{"active":false};返回JSON对象：active为true。|{"active":true};返回JSON对象：done为false。|{"done":false};返回JSON对象：done为true。|{"done":true}'),
    ('json','返回JSON对象：items为空数组。|{"items":[]};返回JSON对象：data为空对象。|{"data":{}};返回JSON对象：result为null。|{"result":null};返回JSON对象：text为空字符串。|{"text":""}'),
    ('open','怎样向朋友礼貌地道谢？|;怎样向同学表达歉意？|;怎样鼓励考试失利的朋友？|;怎样欢迎新同学？|'),
    ('termination','输出单个标点：！|！;输出单个标点：？|？;输出单个标点：，|，;输出单个标点：；|；'),
    ('instruction','列表牛、羊、马的最后一项是什么？|马;列表马、牛、羊的最后一项是什么？|羊;列表桃、杏、梅的最后一项是什么？|梅;列表梅、桃、杏的最后一项是什么？|杏')]
    rows=[]
    for f,(cat,items) in enumerate(families):
        split='dev' if f<15 else 'test'
        for j,item in enumerate(items.split(';')):
            q,a=item.split('|',1); rule='json' if cat=='json' else 'open' if cat=='open' else 'exact'
            rows.append(dict(id=f'v2-{f:02}-{j}',family=f'family-{f:02}',group=f'pair-{f:02}-{j//2}',task_type=cat,input=q+('只输出结果，不解释。' if rule=='exact' else '只输出JSON。' if rule=='json' else ''),expected_output=json.loads(a) if rule=='json' else a,rule=rule,split=split,source='self_authored_v2'))
    return rows

def main():
    p=Path('dataset/eval_v2.jsonl')
    if p.exists(): raise FileExistsError('frozen')
    rows=build(); p.write_text(''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in rows))
    old=[json.loads(l) for l in Path('dataset/eval_v1.jsonl').read_text().splitlines()]
    near=[]
    for r in rows:
        b=max(old,key=lambda o:difflib.SequenceMatcher(None,r['input'],o['input']).ratio())
        sim=difflib.SequenceMatcher(None,r['input'],b['input']).ratio()
        if sim>=.75: near.append({'v2':r['id'],'v1':b['id'],'similarity':sim})
    dump('experiments/task08/v2_manifest.json',dict(sha256=sha256(p),samples=len(rows),seed=808,split='15 development families / 15 holdout families, 60 each',near_duplicate_threshold=.75,near_duplicates=near,exact_duplicates=sum(r['input']==o['input'] for r in rows for o in old),holdout_policy='Do not infer holdout in task08; exclude its families and direct variants from task09 training',open_rubric=['relevance','factual soundness','clarity','completion; manual only, no strict score']))
if __name__=='__main__': main()
