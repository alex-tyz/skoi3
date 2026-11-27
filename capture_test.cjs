const fs = require('node:fs/promises');
const path = require('node:path');
const { chromium } = require('playwright');

const pages = [
  { id: 'profile', section: 'Личный кабинет', title: 'Профиль', fields: ['Имя и фамилия', 'Город'],
    values: ['Мария Орлова', 'Казань', 'Анна Волкова', 'Тверь', 'Илья Смирнов', 'Пермь', 'Елена Попова', 'Уфа', 'Михаил Ким', 'Томск'],
    button: 'Сохранить изменения', note: 'Проверьте данные профиля перед сохранением.' },
  { id: 'delivery', section: 'Мой заказ', title: 'Адрес доставки', fields: ['Улица и дом', 'Интервал доставки'],
    values: ['Лесная, 12', '9:00–11:00', 'Садовая, 4', '10:00–13:00', 'Северная, 8', '15:00–18:00', 'Кленовая, 16', '18:00–20:00', 'Заречная, 9', '12:00–14:00'],
    button: 'Подтвердить адрес', note: 'Курьер свяжется с вами перед доставкой.' },
  { id: 'event', section: 'Бронирование', title: 'Запись на событие', fields: ['Событие', 'Время начала'],
    values: ['Мастерская керамики', '11:00', 'Городская прогулка', '13:30', 'Книжный клуб', '17:00', 'Показ фильма', '19:15', 'Фотовыставка', '16:45'],
    button: 'Подтвердить запись', note: 'Сохраните подтверждение и покажите его на входе.' },
];

const palettes = [
  ['#e8ecf5', '#ffffff', '#2c4390', '#172450', '#c6d0e6'],
  ['#eee9e3', '#fffaf2', '#874721', '#402f24', '#d9cabd'],
  ['#deede7', '#f9fffc', '#22604d', '#203e34', '#b6d3c5'],
  ['#eadfec', '#fffaff', '#7f3274', '#432145', '#d9c2dc'],
  ['#222936', '#323b4d', '#9cc4ff', '#f4f6fd', '#636f85'],
];

function pageHtml(template, index, issue) {
  const [background, panel, accent, ink, border] = palettes[index % palettes.length];
  const [first, second] = template.values.slice(2 * (index % 5), 2 * (index % 5) + 2);
  return `<!doctype html><html lang="ru"><meta charset="utf-8"><title>${template.title}</title>
    <style>
      * { box-sizing: border-box; }
      body { margin: 0; background: ${background}; color: ${ink}; font: ${15 + index % 3}px/1.45 Arial, sans-serif; }
      main { width: calc(100% - 32px); max-width: 405px; margin: 30px auto; padding: 23px;
             background: ${panel}; border: 1px solid ${border}; border-radius: ${12 + index % 4 * 3}px; }
      header { color: ${accent}; font-size: 13px; font-weight: bold; padding-bottom: 9px; }
      h1 { margin: 0 0 18px; font-size: 27px; line-height: 1.25; }
      .field { position: relative; margin: 13px 0; }
      .label { display: block; font-size: 13px; font-weight: bold; margin-bottom: 5px; }
      .value { display: block; border: 1px solid ${border}; padding: 10px 12px; border-radius: 7px; }
      .note { position: relative; margin: 18px 0; padding: 8px 10px; border-left: 3px solid ${accent}; }
      .actions { position: relative; }
      button { background: ${accent}; color: ${index % palettes.length === 4 ? '#222936' : '#fff'};
               border: 0; border-radius: 7px; font: inherit; font-weight: bold; padding: 11px 16px; }
      .delivery header { border-bottom: 1px solid ${border}; margin-bottom: 12px; }
      .delivery .value { border-width: 0 0 1px; border-radius: 0; padding-left: 0; }
      .delivery button { width: 100%; }
      .event h1 { margin-top: 5px; }
      .event .fields { display: grid; grid-template-columns: 1.3fr 1fr; gap: 10px; }
      .event .value { min-height: 64px; }
      .event .actions { text-align: right; }
      .overlap .actions { margin-top: -${43 + index % 3 * 4}px; }
      .event.overlap button { transform: translateX(-55px); }
      .clipped .note { height: 22px; overflow: hidden; }
    </style>
    <main class="${template.id} ${issue}">
      <header>${template.section}</header><h1>${template.title}</h1>
      <div class="fields">
        <div class="field"><span class="label">${template.fields[0]}</span><span class="value">${first}</span></div>
        <div class="field"><span class="label">${template.fields[1]}</span><span class="value">${second}</span></div>
      </div>
      <p class="note">${template.note}</p>
      <div class="actions"><button>${template.button}</button></div>
    </main></html>`;
}

async function run() {
  const output = path.resolve(process.argv[2] || path.join(__dirname, 'data', 'test'));
  const browser = await chromium.launch({ executablePath: process.env.LAB3_CHROME || undefined });
  const rows = ['path,template,variant,class,defect_type'];
  try {
    const screen = await browser.newPage({ viewport: { width: 360, height: 500 }, deviceScaleFactor: 1 });
    for (const template of pages) {
      for (let index = 0; index < 10; index += 1) {
        const variant = String(index + 1).padStart(2, '0');
        const defect = index % 2 ? 'clipped' : 'overlap';
        await screen.setViewportSize({ width: 340 + index * 9, height: 490 });
        for (const issue of ['none', defect]) {
          const label = issue === 'none' ? 'ok' : 'defect';
          const filename = `${template.id}_${variant}.png`;
          const relative = `${label}/${filename}`;
          await fs.mkdir(path.join(output, label), { recursive: true });
          await screen.setContent(pageHtml(template, index, issue), { waitUntil: 'load' });
          await screen.screenshot({ path: path.join(output, relative), animations: 'disabled' });
          rows.push(`${relative},${template.id},${variant},${label},${issue}`);
        }
      }
    }
    await fs.writeFile(path.join(output, 'labels.csv'), `${rows.join('\n')}\n`, 'utf8');
    console.log(`${rows.length - 1} test screenshots in ${output}`);
  } finally {
    await browser.close();
  }
}

run().catch((error) => {
  console.error(error);
  process.exitCode = 1;
});
