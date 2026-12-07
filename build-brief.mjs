// 由 Markdown 生成《选题依据与资料清单》docx
import { readFileSync, writeFileSync } from 'node:fs';
import { execFileSync } from 'node:child_process';

const DIR = 'C:/Users/boywi/Desktop/文件集中地/毕设-心电心律失常分类';
const SRC = `${DIR}/选题依据与资料清单.md`;
const TMP = `${DIR}/.brief-build.docx`;
const OUT = `${DIR}/毕业设计选题依据与资料清单.docx`;

const HEI = '黑体', SONG = '宋体', TNR = 'Times New Roman';
const cli = (a) => execFileSync('officecli', a, { encoding: 'utf8', maxBuffer: 256 * 1024 * 1024 });
const cliJson = (a) => JSON.parse(cli(a));

const HF = { 'font.latin': TNR, 'font.ea': SONG, color: '000000' };
const ST = {
  title: { ...HF, 'font.latin': HEI, 'font.ea': HEI, size: '16pt', align: 'center', firstLineIndent: '0pt', lineSpacing: '1.5x', spaceBefore: '6pt', spaceAfter: '12pt' },
  h1: { ...HF, 'font.latin': HEI, 'font.ea': HEI, size: '15pt', align: 'left', firstLineIndent: '0pt', lineSpacing: '1.5x', spaceBefore: '12pt', spaceAfter: '6pt' },
  h2: { ...HF, 'font.latin': HEI, 'font.ea': HEI, size: '14pt', align: 'left', firstLineIndent: '0pt', lineSpacing: '1.5x', spaceBefore: '10pt', spaceAfter: '4pt' },
  body: { ...HF, size: '12pt', align: 'justify', firstLineIndent: '24pt', lineSpacing: '1.5x' },
  note: { ...HF, size: '10.5pt', align: 'left', firstLineIndent: '0pt', lineSpacing: '1.5x' },
  meta: { ...HF, 'font.latin': HEI, 'font.ea': HEI, size: '12pt', align: 'center', firstLineIndent: '0pt', lineSpacing: '1.5x', spaceAfter: '6pt' },
};

const lines = readFileSync(SRC, 'utf8').split(/\r?\n/);
const ops = [];
const plans = [];
const push = (props, text) => { ops.push({ command: 'add', parent: '/body', type: 'paragraph', props: { text, ...props } }); plans.push('p'); };

let i = 0;
while (i < lines.length) {
  const raw = lines[i];
  const t = raw.trim();
  if (!t) { i++; continue; }

  if (/^---+$/.test(t)) { i++; continue; }
  if (/^#\s+/.test(t) && !/^##/.test(t)) { push(ST.title, t.slice(2)); i++; continue; }
  if (/^##\s+/.test(t)) { push(ST.h1, t.slice(3)); i++; continue; }
  if (/^###\s+/.test(t)) { push(ST.h2, t.slice(4)); i++; continue; }
  if (/^\*\*题目：/.test(t)) { push(ST.meta, t.replace(/\*\*/g, '')); i++; continue; }
  if (/^\*\*/.test(t) && /\*\*$/.test(t)) { push(ST.h2, t.replace(/\*\*/g, '')); i++; continue; }

  // 表格
  if (t.startsWith('|')) {
    const block = [];
    while (i < lines.length && lines[i].trim().startsWith('|')) { block.push(lines[i].trim()); i++; }
    const rows = block
      .filter((r) => !/^\|[\s:|-]+\|$/.test(r))
      .map((r) => r.replace(/^\||\|$/g, '').split('|').map((c) => c.trim().replace(/\*\*/g, '')));
    const nCol = Math.max(...rows.map((r) => r.length));
    const w = rows.map((r) => r.map((c) => [...c].reduce((a, ch) => a + (/[\u3000-\u9fff]/.test(ch) ? 2 : 1), 0)));
    const colMax = Array.from({ length: nCol }, (_, c) => Math.max(4, ...w.map((r) => r[c] || 0)));
    // 用 0.85 次幂压缩长短列差距，再等比放大到版心宽度，避免长文本列被挤窄
    const raw_ = colMax.map((v) => Math.pow(v, 0.85));
    const sum_ = raw_.reduce((a, b) => a + b, 0);
    const TEXTW = 9638;
    const widths = raw_.map((v) => Math.max(760, Math.round((v / sum_) * TEXTW)));
    const scale = TEXTW / widths.reduce((a, b) => a + b, 0);
    const finalW = widths.map((v) => Math.round(v * scale));
    const data = rows.map((r) => r.map((c) => `"${String(c).replace(/"/g, '""')}"`).join(',')).join(';');
    ops.push({
      command: 'add', parent: '/body', type: 'table',
      props: { data, layout: 'fixed', align: 'center', colWidths: finalW.join(','), border: 'single;4;000000', 'border.horizontal': 'single;4;000000' },
    });
    plans.push('tbl');
    continue;
  }

  // 引用说明（> 开头）
  if (t.startsWith('>')) { push(ST.note, t.replace(/^>\s*/, '')); i++; continue; }

  // 正文：去掉 markdown 强调与行内代码
  const clean = t
    .replace(/`([^`]*)`/g, '$1')
    .replace(/\*\*([^*]+)\*\*/g, '$1')
    .replace(/^\d+\.\s+/, (m) => m)
    .replace(/^-\s+/, '· ');
  push(ST.body, clean);
  i++;
}

console.log('段落/表格项:', ops.length, '其中表格:', plans.filter((p) => p === 'tbl').length);

try { cli(['close', TMP]); } catch { /* 文件不存在时忽略 */ }
try { cli(['create', TMP, '--type', 'docx', '--force']); } catch (e) { /* 已存在 */ }
writeFileSync(`${DIR}/ops-brief.json`, JSON.stringify(ops), 'utf8');
const r = cliJson(['batch', TMP, '--input', `${DIR}/ops-brief.json`, '--json']);
console.log('写入:', ops.length, '项', r.success ? 'OK' : JSON.stringify(r).slice(0, 300));

// 表格字体
const deep = cliJson(['get', TMP, '/body', '--depth', '4', '--json']).data.results[0];
const cellOps = [];
for (const tb of (deep.children || []).filter((c) => c.type === 'table')) {
  const trs = (tb.children || []).filter((c) => c.type === 'row' || c.type === 'tr');
  trs.forEach((tr, ri) => {
    for (const tc of (tr.children || []).filter((c) => c.type === 'cell' || c.type === 'tc')) {
      cellOps.push({ command: 'set', path: tc.path, props: ri === 0
        ? { bold: 'true', align: 'center', 'font.latin': TNR, 'font.ea': HEI, size: '9pt' }
        : { align: 'left', 'font.latin': TNR, 'font.ea': SONG, size: '9pt' } });
    }
  });
}
if (cellOps.length) {
  writeFileSync(`${DIR}/ops-brief-cells.json`, JSON.stringify(cellOps), 'utf8');
  const rc = cliJson(['batch', TMP, '--input', `${DIR}/ops-brief-cells.json`, '--json']);
  console.log('表格样式:', cellOps.length, '项', rc.success ? 'OK' : 'FAIL');
}

cli(['save', TMP]);
cli(['close', OUT]);
writeFileSync(OUT, readFileSync(TMP));
console.log('输出:', OUT);
