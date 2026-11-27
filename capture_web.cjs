const fs = require('node:fs/promises');
const path = require('node:path');
const { chromium } = require('playwright');

const layouts = {
  train: [
    ['invoice', 'Оплата счёта', 'Сумма к оплате', 'Способ оплаты', 'Оплатить', 'Банк может запросить дополнительное подтверждение операции.'],
    ['support', 'Обращение в поддержку', 'Тема', 'Номер заявки', 'Отправить обращение', 'Ответ появится в личном кабинете после обработки обращения.'],
    ['workspace', 'Workspace settings', 'Workspace name', 'Access level', 'Save workspace', 'Members will be notified of changes to the default settings.'],
    ['library', 'Абонемент', 'Библиотека', 'Срок действия', 'Продлить абонемент', 'Электронный абонемент обновится после подтверждения заявки.'],
    ['return', 'Возврат покупки', 'Номер заказа', 'Причина возврата', 'Создать заявку', 'Вложите товар и распечатанную квитанцию в одну упаковку.'],
  ],
  val: [
    ['booking', 'Перенос визита', 'Филиал', 'Дата визита', 'Перенести визит', 'Информация о новом времени придёт в уведомлении.'],
    ['newsletter', 'Newsletter preferences', 'Email address', 'Frequency', 'Update preferences', 'Your new preferences will apply from the next mailing.'],
  ],
};

const colors = [
  ['#eef2f8', '#ffffff', '#2a458c', '#15254a', '#c9d5ec'],
  ['#f3ede4', '#fffdf8', '#83522d', '#402c24', '#e2d3c4'],
  ['#e4f0e9', '#fdfffd', '#2a6555', '#1b3933', '#c9e0d4'],
  ['#f1e8f1', '#fffaff', '#833c76', '#492846', '#dfcce1'],
  ['#252a35', '#343c4c', '#a7c4f8', '#f1f4fb', '#6f7e93'],
];

function html(layout, variant) {
  const [id, title, first, second, action, note] = layout;
  const [background, panel, accent, ink, border] = colors[variant % colors.length];
  return `<!doctype html><html lang="ru"><meta charset="utf-8"><title>${title}</title>
    <style>
      * { box-sizing: border-box; }
      body { margin: 0; background: ${background}; color: ${ink}; font: ${15 + variant % 4}px/1.4 Arial, sans-serif; }
      main { margin: ${20 + variant % 7 * 4}px auto; padding: ${19 + variant % 5}px;
             max-width: 412px; width: calc(100% - ${24 + variant % 5 * 4}px); background: ${panel};
             border: 1px solid ${border}; border-radius: ${8 + variant % 5 * 3}px; }
      h1 { font-size: ${22 + variant % 5}px; margin: 8px 0 20px; }
      header { border-bottom: 1px solid ${border}; color: ${accent}; font-size: 13px; font-weight: bold; padding-bottom: 8px; }
      .fields { display: ${variant % 3 === 0 ? 'grid' : 'block'}; grid-template-columns: 1fr 1fr; gap: 10px; }
      .field { margin-bottom: ${10 + variant % 4}px; }
      .label { display: block; font-size: 13px; font-weight: bold; }
      .value { margin-top: 4px; padding: 9px; border: 1px solid ${border}; border-radius: 7px; min-height: 41px; }
      .note { margin: 17px 0 ${9 + variant % 7}px; padding: 8px 10px; border-left: 3px solid ${accent}; }
      .note span { display: block; }
      .actions { text-align: ${variant % 4 === 1 ? 'right' : 'left'}; }
      button { position: relative; background: ${accent}; color: ${variant % 5 === 4 ? '#242a36' : '#fff'};
               border: 0; border-radius: 7px; font: inherit; font-weight: bold; padding: 10px 14px; }
      .invoice .actions, .return .actions { text-align: left; }
      .support .value, .newsletter .value { border-width: 0 0 1px; border-radius: 0; }
      .workspace header, .library header { border-bottom: 0; }
      .booking button { width: 100%; }
    </style>
    <main class="${id}">
      <header>${variant % 2 ? '02 / 02' : '01 / 02'}</header><h1>${title}</h1>
      <div class="fields">
        <div class="field"><span class="label">${first}</span><div class="value">${1024 + variant * 37}</div></div>
        <div class="field"><span class="label">${second}</span><div class="value">${variant % 2 ? 'Standard' : '12:00'}</div></div>
      </div>
      <p class="note"><span>${note}</span></p>
      <div class="actions"><button>${action}</button></div>
    </main></html>`;
}

async function addDefect(page, issue, variant) {
  const visible = await page.evaluate(({ issue, variant }) => {
    const note = document.querySelector('.note span');
    const button = document.querySelector('button');
    if (issue === 'clipped') {
      const height = note.getBoundingClientRect().height;
      note.style.clipPath = `inset(0 0 ${height - 9 - variant % 5}px 0)`;
      return height > 14;
    }
    const box = note.getBoundingClientRect();
    const action = button.getBoundingClientRect();
    const dx = box.left + 5 + variant % 12 - action.left;
    const dy = box.bottom - 16 - variant % 11 - action.top;
    button.style.transform = `translate(${dx}px, ${dy}px)`;
    return button.getBoundingClientRect().top < box.bottom - 10;
  }, { issue, variant });
  if (!visible) throw new Error(`Defect was outside the visible content: ${issue}, ${variant}`);
}

async function capture() {
  const output = path.resolve(process.argv[2] || path.join(__dirname, 'data', 'web'));
  const browser = await chromium.launch({ executablePath: process.env.LAB3_CHROME || undefined });
  const rows = ['path,split,layout,class,defect_type'];
  try {
    const screen = await browser.newPage({ deviceScaleFactor: 1 });
    for (const [split, group] of Object.entries(layouts)) {
      for (const label of ['ok', 'defect']) {
        await fs.mkdir(path.join(output, split, label), { recursive: true });
      }
      for (const layout of group) {
        const variations = split === 'train' ? 40 : 20;
        for (let variant = 0; variant < variations; variant += 1) {
          await screen.setViewportSize({ width: 338 + variant % 17 * 6, height: 490 });
          await screen.setContent(html(layout, variant), { waitUntil: 'load' });
          const issue = variant % 2 ? 'clipped' : 'overlap';
          for (const label of ['ok', 'defect']) {
            if (label === 'defect') await addDefect(screen, issue, variant);
            const relative = `${split}/${label}/${layout[0]}_${variant}.png`;
            await screen.screenshot({ path: path.join(output, relative), animations: 'disabled' });
            rows.push(`${relative},${split},${layout[0]},${label},${label === 'ok' ? 'none' : issue}`);
          }
        }
      }
    }
    await fs.writeFile(path.join(output, 'labels.csv'), `${rows.join('\n')}\n`, 'utf8');
    console.log(`${rows.length - 1} screenshots in ${output}`);
  } finally {
    await browser.close();
  }
}

capture().catch((error) => {
  console.error(error);
  process.exitCode = 1;
});
