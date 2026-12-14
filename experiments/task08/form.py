"""Independent syntactic form diagnostic on explicitly parseable request subsets.
Added after inference; never used for strategy selection or content credit.
"""
import re,json

def syntactic_form(sample,text):
    if sample['rule']=='json':
        try:json.loads(text);return True
        except (ValueError,TypeError):return False
    if isinstance(sample['expected_output'],str) and re.fullmatch(r'\d+',sample['expected_output']) and ('数字' in sample['input']):
        return bool(re.fullmatch(r'\s*\d+\s*',text))
    if '转为大写' in sample['input']:
        return bool(re.fullmatch(r'\s*[A-Z]+\s*',text))
    return None
