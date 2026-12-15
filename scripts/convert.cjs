// Local authorized converter. Fail closed on SHA256 mismatch; never silently strip.
const fs = require('node:fs');
const crypto = require('node:crypto');
const path = require('node:path');
const [file, expected] = process.argv.slice(2);
if (!file || !/^[0-9a-f]{64}$/i.test(expected || '')) throw Error('usage: node scripts/convert.cjs converter.js sha256 < input.jsonl');
const hash = crypto.createHash('sha256').update(fs.readFileSync(file)).digest('hex');
if (hash !== expected.toLowerCase()) throw Error('converter hash mismatch');
const api = require(path.resolve(file));
if (typeof api.fromCqn !== 'function' || !api.selfTest().ok) throw Error('converter API/self-test failure');
for (const line of fs.readFileSync(0,'utf8').split(/\r?\n/).filter(Boolean)) {
  const row=JSON.parse(line);
  for(const key of ['context','target']) {
    const r=api.fromCqn(row[key]);
    if (typeof r.cvss !== 'string') throw Error('invalid converter output');
    if (!/^[a-z ]*$/.test(r.cvss)) throw Error('outside B27 alphabet; preserve original and handle explicitly');
    row[key+'_cvss']=r.cvss;
  }
  row.converter_sha256=hash;
  console.log(JSON.stringify(row));
}
