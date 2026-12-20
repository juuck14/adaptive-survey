"""Parse human SP survey directly from the supplied Excel using streaming XML.

Only the human survey is used here. Does not read any Response Generator fitted
coefficients. The Excel input is never copied into this package or modified.
"""
from __future__ import annotations
import collections
from dataclasses import dataclass
import re
from pathlib import Path
from typing import Optional
import xml.etree.ElementTree as ET
import zipfile
import numpy as np

from choice_model import (
    ALTERNATIVES, ATTRIBUTES, PERSON_FIELDS,
    build_fixed_matrix, build_random_matrix,
)

XMLNS = '{http://schemas.openxmlformats.org/spreadsheetml/2006/main}'
DEFAULT_HUMAN_XLSX = (Path(__file__).resolve().parent.parent /
                      'Nemotron_Generator_Integration/data/1. all_blocks.xlsx')


def iter_excel_records(path: Path):
    """Iterate row dictionaries, reading one sheet row at a time (low memory)."""
    with zipfile.ZipFile(path) as book:
        strings = []
        if 'xl/sharedStrings.xml' in book.namelist():
            root = ET.fromstring(book.read('xl/sharedStrings.xml'))
            strings = [''.join(node.itertext()) for node in root.findall(XMLNS+'si')]
        sheet_names = [n for n in book.namelist()
                       if re.fullmatch(r'xl/worksheets/sheet\d+\.xml', n)]
        if len(sheet_names) != 1:
            raise ValueError(f'Expected exactly one data worksheet, found {sheet_names}')
        header = None
        with book.open(sheet_names[0]) as stream:
            for _, element in ET.iterparse(stream, events=('end',)):
                if element.tag != XMLNS+'row':
                    continue
                cells = {}
                for c in element.findall(XMLNS+'c'):
                    col = re.match(r'[A-Z]+', c.attrib['r']).group()
                    number = 0
                    for letter in col:
                        number = 26*number + (ord(letter)-64)
                    idx = number-1
                    v = c.find(XMLNS+'v')
                    if v is not None:
                        val = strings[int(v.text)] if c.get('t')=='s' else v.text
                    else:
                        inline = c.find(XMLNS+'is')
                        val = ''.join(inline.itertext()) if inline is not None else ''
                    cells[idx] = val
                if header is None:
                    header = [cells.get(j, '') for j in range(max(cells)+1)]
                    required = {'ID','CSET','CHOICE', *ALTERNATIVES,
                                'GEN_Z','GEND_F','GEND_PNO',
                                'EDU_1','EDU_2','EDU_3','EDU_5','EDU_6',*ATTRIBUTES}
                    missing = required.difference(header)
                    if missing:
                        raise ValueError(f'Missing source columns: {missing}')
                else:
                    yield {name: cells.get(j, '') for j, name in enumerate(header)
                           if name in required}
                element.clear()


def binary(value, field):
    try:
        out = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f'Expected binary {field}: {value!r}') from exc
    if out not in (0.0, 1.0):
        raise ValueError(f'Nonbinary {field}: {value!r}')
    return int(out)


def get_person(row):
    d = {f:binary(row[f],f) for f in PERSON_FIELDS if f != 'GEND_O'}
    d['GEND_O'] = 0  # This indicator does not occur in the supplied human worksheet.
    return d


@dataclass
class HumanSurvey:
    respondent_ids: list[str]
    persons: list[dict]
    tasks: list[list[dict]]
    answers: list[list[int]]
    blocks: list[int]


def load_human_survey(path: Path = DEFAULT_HUMAN_XLSX) -> HumanSurvey:
    """Load and validate 9 four-alternative questions per human respondent."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f'Human SP file not found: {path}')
    grouped = collections.defaultdict(lambda:collections.defaultdict(list))
    persons = {}
    attr_signatures = {}
    observed = 0
    for row in iter_excel_records(path):
        observed += 1
        uid = str(row['ID'])
        if not re.fullmatch(r'[1-6]_\d+', uid):
            raise ValueError(f'Invalid respondent ID: {uid}')
        block = int(uid.split('_')[0]); cset=int(float(row['CSET']))
        person = get_person(row)
        if uid in persons and person != persons[uid]:
            raise ValueError(f'Inconsistent respondent demographics for {uid}')
        persons[uid] = person
        alt = [a for a in ALTERNATIVES if binary(row[a], a)]
        if len(alt)!=1:
            raise ValueError(f'Invalid alternative indicators for {uid}, CSET {cset}')
        attrs = {a:binary(row[a],a) for a in ATTRIBUTES} if alt[0]!='NONE' else {}
        is_chosen = binary(row['CHOICE'],'CHOICE')
        grouped[uid][cset].append((alt[0],attrs,is_chosen))
    ids = sorted(grouped, key=lambda v:(int(v.split('_')[0]),int(v.split('_')[1])))
    out_persons, out_tasks, out_answers, out_blocks = [], [], [], []
    for uid in ids:
        block = int(uid.split('_')[0]); cs = grouped[uid]
        if set(cs)!=set(range(1,10)):
            raise ValueError(f'{uid}: expected CSET 1..9, got {sorted(cs)}')
        p_tasks=[]; p_answers=[]
        for cset in sorted(cs):
            raw=cs[cset]
            if len(raw)!=4 or set(a for a,_,_ in raw)!=set(ALTERNATIVES):
                raise ValueError(f'{uid} Q{cset}: invalid alternative rows')
            r = {a:(attrs,choice) for a,attrs,choice in raw}
            if sum(v[1] for v in r.values())!=1:
                raise ValueError(f'{uid} Q{cset}: not exactly one selected alternative')
            question = {'block':block,'cset':cset,'task_id':f'B{block}_Q{cset}',
                'time_code': ('2H' if block<=2 else '12H' if block<=4 else '24H'),
                'alternatives': [r[a][0] for a in ALTERNATIVES]}
            signature = tuple(tuple(sorted(a.items())) for a in question['alternatives'])
            if (block,cset) in attr_signatures and attr_signatures[block,cset]!=signature:
                raise ValueError(f'Inconsistent task attributes across respondents: {block=} {cset=}')
            attr_signatures[block,cset]=signature
            # Validation of feature coding and input values.
            build_fixed_matrix(question, persons[uid])
            p_tasks.append(question)
            p_answers.append(ALTERNATIVES.index(next(a for a in ALTERNATIVES if r[a][1])))
        out_persons.append(persons[uid]); out_tasks.append(p_tasks)
        out_answers.append(p_answers); out_blocks.append(block)
    if len(ids)!=621 or observed!=len(ids)*9*4:
        raise ValueError(f'Unexpected human data size: {len(ids)} people, {observed} rows')
    if len(attr_signatures)!=54:
        raise ValueError(f'Expected 54 distinct tasks, got {len(attr_signatures)}')
    return HumanSurvey(ids,out_persons,out_tasks,out_answers,out_blocks)


def to_design_arrays(survey:HumanSurvey, train_ids, random_names):
    train_ids = set(train_ids)
    unknown = train_ids.difference(survey.respondent_ids)
    if unknown:
        raise ValueError(f'Unknown training IDs: {sorted(unknown)[:5]}')
    indices = [i for i,k in enumerate(survey.respondent_ids) if k in train_ids]
    if not indices:raise ValueError('Training respondent IDs are empty')
    X = np.stack([[build_fixed_matrix(q, survey.persons[i]) for q in survey.tasks[i]]
                  for i in indices])
    Z = np.stack([[build_random_matrix(q,survey.persons[i],random_names) for q in survey.tasks[i]]
                  for i in indices])
    y = np.asarray([survey.answers[i] for i in indices],dtype=int)
    return X,Z,y
