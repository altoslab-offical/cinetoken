import {decode,encode} from '@toon-format/toon'; import fs from 'fs';
import {encode as tok} from 'gpt-tokenizer/encoding/o200k_base';
const src=fs.readFileSync('v1.toon','utf8');
try{const d=decode(src); console.log('OK', d.shots.length,'rows'); console.log(JSON.stringify(d.shots[2])); console.log(JSON.stringify(d.shots[5])); console.log('tokens(v1 doc)=',tok(src).length,' re-encoded canonical:\n'+encode(d).split('\n').slice(5,8).join('\n'));}catch(e){console.log('ERR',e.message)}
