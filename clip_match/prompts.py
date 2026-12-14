import json
import re
import unicodedata
from pathlib import Path


def load_config(path=None):
    return json.loads(Path(path or Path(__file__).with_name('config.json')).read_text(encoding='utf-8'))


def normalize(text, cfg):
    text = unicodedata.normalize('NFKC', text).casefold().strip(' \t\n.,!?。')
    text = ' '.join(text.split())
    if (re.search(r'\b(?:humans?|persons?|people|men|man|women|woman|boys?|girls?|child|children|baby|hands?|faces?)\b', text.replace('_', ' '))
            or re.search('人|男孩|女孩|孩子|儿童|小孩|婴儿|手(?!表)|脸', text)):
        return None, 'unsafe_prompt'
    if not text or re.search(r"\b(?:not|never|stop|except|and|or|without|don['’]?t)\b|不要|别抓|停止|除了", text):
        return None, 'invalid_prompt'
    if re.search('[\u4e00-\u9fff]', text):
        noun = re.sub(r'^(?:请)?(?:帮我)?(?:把)?(?:抓取|抓起|拿起|选出|选择|找到|抓|拿|找)?(?:一只|一个|一朵|一张|那只|那个)?', '', text)
        noun = re.sub(r'(?:的)?(?:图片|照片|图案|方块|物块)$', '', noun)
        if noun in cfg.get('chinese_aliases', {}):
            return cfg['chinese_aliases'][noun], None
        if noun in cfg['chinese']:
            return cfg['chinese'][noun], None
        for key, color in sorted(cfg['colors'].items(), key=lambda item: len(item[0]), reverse=True):
            rest = re.sub('^' + re.escape(key) + '色?的?', '', noun)
            if rest in cfg.get('chinese_aliases', {}):
                return color + ' ' + cfg['chinese_aliases'][rest].split(' ', 1)[-1], None
            if rest != noun and rest in cfg['chinese']:
                return color + ' ' + cfg['chinese'][rest], None
        return None, 'unsupported_prompt'
    text = re.sub(r'^(?:please )?(?:(?:pick up|pick|grab|take|select|choose|find|locate|show me) )?', '', text)
    text = re.sub(r'^(?:(?:a|an|the) )?(?:(?:photo|picture|image) of )?(?:(?:a|an|the) )?', '', text)
    if not re.fullmatch(r"[a-z0-9][a-z0-9 '\-]{0,95}", text) or text in {'a', 'an', 'the', 'pick', 'grab', 'pick up'}:
        return None, 'invalid_prompt'
    for alias, name in sorted(cfg['aliases'].items(), key=lambda item: len(item[0]), reverse=True):
        if text == alias or text.endswith(' ' + alias):
            return text[:-len(alias)] + name, None
    return text, None


def prompts(label, cfg):
    breeds = set(cfg.get('breed_labels', []))
    color, separator, noun = label.partition(' ')
    if (label in breeds or (separator and noun in breeds)) and cfg.get('breed_templates'):
        article = 'an' if label.split()[0][0] in 'aeiou' else 'a'
        return [template.format(label=label, article=article) for template in cfg['breed_templates']]
    names = [label, *cfg['synonyms'].get(label, [])]
    result = [template.format(label=name, article='an' if name[0] in 'aeiou' else 'a')
              for name in names for template in cfg['templates']]
    animals = cfg.get('animals', [])
    for name in names:
        color, separator, animal = name.partition(' ')
        if separator and animal in animals:
            result.extend(template.format(color=color, animal=animal)
                          for template in cfg.get('animal_attribute_templates', []))
    return result
