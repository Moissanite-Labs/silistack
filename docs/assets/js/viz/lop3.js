// One instruction, any 3-input gate. The GPU instruction lop3.b32 (and AVX-512 vpternlogd) takes
// three 32-bit words and an 8-bit immediate. The immediate is a truth table: for every bit position
// the three input bits form an index (a << 2 | b << 1 | c) and the output bit is that entry of the
// table (holoemit's evalLutBool / evalLop3). holoemit proves three opcodes exact for all 32-bit
// inputs: XOR3 (0x96), majority (0xE8) and multiplexer (0xCA). Only XOR3 is emitted, by its
// folded-parity kernel ((w>>1) ^ (w>>2) ^ (w>>3)) & 1. Exact bitwise arithmetic.

import { INK, accentOf, animate, button, canvas2d, controls, el, mulberry32, readouts, rgba, segmented, slider, stage, statusLine } from '../lib/kit.js';

/** lop3: apply the 8-entry truth table `imm` to every bit position of three 32-bit words. */
export function lop3(a, b, c, imm) {
  let out = 0;
  for (let i = 0; i < 32; i += 1) {
    const idx = (((a >>> i) & 1) << 2) | (((b >>> i) & 1) << 1) | ((c >>> i) & 1);
    out |= ((imm >>> idx) & 1) << i;
  }
  return out >>> 0;
}

export const PRESETS = [
  { imm: 0x96, label: 'XOR3 0x96', name: 'three-way XOR', ref: (a, b, c) => (a ^ b ^ c) >>> 0 },
  { imm: 0xe8, label: 'MAJ 0xE8', name: 'majority', ref: (a, b, c) => ((a & b) | (a & c) | (b & c)) >>> 0 },
  { imm: 0xca, label: 'MUX 0xCA', name: 'multiplexer (a picks b or c)', ref: (a, b, c) => ((a & b) | (~a & c)) >>> 0 },
];

const hex8 = (n) => `0x${(n >>> 0).toString(16).toUpperCase().padStart(8, '0')}`;

export default function mount(root) {
  const accent = accentOf(root);
  const rand = mulberry32(0x10f3);
  const word = () => (Math.floor(rand() * 0x10000) * 0x10000 + Math.floor(rand() * 0x10000)) >>> 0;
  let a = word();
  let b = word();
  let c = word();
  let imm = 0x96;
  let bit = 21;

  const top = controls(root, true);
  const seg = segmented(top, { label: 'Truth table preset', options: PRESETS.map((p) => ({ value: p.imm, label: p.label })), value: imm, onChange: (v) => { imm = v; refresh(); } });
  button(top, { label: 'New words', onClick: () => { a = word(); b = word(); c = word(); refresh(); } });
  const tableRow = el('div', { class: 'viz-controls', role: 'group', 'aria-label': 'Truth table bits; press to toggle' });
  tableRow.append(el('span', { class: 'viz-label' }, 'table bit for abc ='));
  const cells = Array.from({ length: 8 }, (_, idx) => {
    const btn = el('button', { type: 'button', class: 'btn btn-sm', 'aria-pressed': 'false', title: `Output when a b c = ${idx.toString(2).padStart(3, '0')}` }, '');
    btn.addEventListener('click', () => {
      imm ^= 1 << idx;
      seg.set(imm);
      refresh();
    });
    tableRow.append(btn);
    return btn;
  });
  root.append(tableRow);
  const st = stage(root);
  const view = canvas2d(st, {
    aspect: 0.3,
    minHeight: 170,
    maxHeight: 210,
    label: 'Four rows of 32 bits: the input words a, b and c and the output word. One bit column is highlighted to show how its three input bits pick an entry of the truth table.',
  });
  const bottom = controls(root);
  slider(bottom, { label: 'inspect bit', min: 0, max: 31, step: 1, value: bit, onChange: (v) => { bit = v; refresh(); } });
  const out = readouts(root, [
    { key: 'imm', label: 'immediate' },
    { key: 'out', label: 'output word' },
    { key: 'col', label: 'this bit: a b c → index' },
    { key: 'check', label: 'against plain logic' },
  ]);
  const status = statusLine(root);

  function refresh() {
    const res = lop3(a, b, c, imm);
    cells.forEach((btn, idx) => {
      const on = (imm >>> idx) & 1;
      btn.textContent = `${idx.toString(2).padStart(3, '0')} → ${on}`;
      btn.setAttribute('aria-pressed', String(!!on));
    });
    const ia = (a >>> bit) & 1;
    const ib = (b >>> bit) & 1;
    const ic = (c >>> bit) & 1;
    const idx = (ia << 2) | (ib << 1) | ic;
    out.set('imm', `0x${imm.toString(16).toUpperCase().padStart(2, '0')}`, 'acc');
    out.set('out', hex8(res));
    out.set('col', `${ia} ${ib} ${ic} → ${idx} → ${(imm >>> idx) & 1}`);
    const preset = PRESETS.find((p) => p.imm === imm);
    if (preset) {
      const same = preset.ref(a, b, c) === res;
      out.set('check', same ? 'equal, all 32 bits' : 'mismatch', same ? 'ok' : 'bad');
      status.set(
        `0x${imm.toString(16).toUpperCase()} is the ${preset.name}: one instruction, no branches, 32 lanes of logic at once. ` +
          (imm === 0x96
            ? 'holoemit’s folded-parity kernel computes ((w≫1) ⊕ (w≫2) ⊕ (w≫3)) & 1 with this one opcode, and its Lean proof covers every one of the 2<sup>96</sup> input triples by a per-bit case analysis. '
            : 'holoemit proves this opcode too, although none of its three emitted kernels uses it. ') +
          'On AVX-512 the same table drives vpternlogd across 16 lanes of 32 bits.',
      );
    } else {
      out.set('check', 'custom table');
      status.set(`A custom table: any of the 256 three-input Boolean functions is one immediate away. Bit ${bit} reads inputs ${ia}${ib}${ic}, looks up entry ${idx} and outputs ${(imm >>> idx) & 1}.`);
    }
    loop.kick();
  }

  function draw() {
    const { ctx, width: w, height: h } = view;
    ctx.clearRect(0, 0, w, h);
    const padL = 26;
    const padR = 8;
    const cw = (w - padL - padR) / 32;
    const rows = [
      ['a', a, '#e9eef8'],
      ['b', b, '#e9eef8'],
      ['c', c, '#e9eef8'],
      ['out', lop3(a, b, c, imm), accent],
    ];
    const rh = (h - 26) / 4.4;
    ctx.font = '10px "JetBrains Mono", monospace';
    const colX = padL + (31 - bit) * cw;
    ctx.fillStyle = rgba(accent, 0.12);
    ctx.fillRect(colX, 4, cw, h - 22);
    rows.forEach(([name, value, colour], r) => {
      const y = 8 + r * rh + (r === 3 ? rh * 0.4 : 0);
      ctx.fillStyle = r === 3 ? accent : INK.lo;
      ctx.textAlign = 'left';
      ctx.fillText(name, 4, y + rh * 0.55);
      for (let i = 0; i < 32; i += 1) {
        const on = (value >>> (31 - i)) & 1;
        const x = padL + i * cw;
        ctx.fillStyle = on ? rgba(colour, r === 3 ? 0.95 : 0.75) : rgba('#94a3b8', 0.12);
        ctx.fillRect(x + 1, y, Math.max(2, cw - 2), rh * 0.72);
      }
    });
    ctx.strokeStyle = '#fff';
    ctx.lineWidth = 1;
    ctx.strokeRect(colX + 0.5, 4.5, cw - 1, h - 23);
    ctx.fillStyle = INK.lo;
    ctx.textAlign = 'left';
    ctx.fillText('bit 31', padL, h - 4);
    ctx.textAlign = 'right';
    ctx.fillText('bit 0', w - padR, h - 4);
  }

  const loop = animate(root, draw);
  view.onResize = () => loop.kick();
  refresh();
  return {
    destroy() {
      loop.stop();
      view.destroy();
    },
  };
}
