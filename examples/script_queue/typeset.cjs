// Shape text locally, including right-to-left and vertical scripts.
const { chromium } = require(process.argv[2] || 'playwright');
const fs = require('node:fs');
const assert = require('node:assert/strict');
const forms = require('./sentences.json');
const variants = process.argv.includes('--semantic') ? require('../semantic_queue/variants.json') : null;
const dir = 'build';
fs.mkdirSync(dir, { recursive: true });

(async () => {
  const browser = await chromium.launch({channel: 'msedge', headless: true});
  try {
    const page = await browser.newPage({viewport: {width: 1500, height: 1100}});
    await page.setContent(`<!doctype html><meta charset="UTF-8">
    <style>
      body{margin:0}
      main{position:absolute;left:0;top:0;padding:16px;background:transparent;
        color:#143936;white-space:nowrap;font:68px/1.4 Arial,sans-serif}
      [lang="ja-Jpan"]{font-family:"Yu Gothic"}
      [lang="ko-Kore"]{font-family:"Malgun Gothic"}
      [lang="zh-Hans"],[lang="vi-Hani"]{font-family:"Microsoft YaHei"}
      .column{font:66px/1.6 "Mongolian Baiti";writing-mode:vertical-lr}
    </style><main></main>`);
    const label = page.locator("main");
    for (const [i,f] of forms.entries()) {
      const extra = variants ? [["same",variants[f.id].stop[0]],["short",variants[f.id].short[2]]] :
        [["tea",f.give[1]],["no-tea",f.stop[1]]];
      for (const [kind,words] of [["request",f.give[0]],["negation",f.stop[0]],...extra]) {
        await label.evaluate(async (el,{id,words}) => {
          el.lang=id;
          el.dir=id==='ug-Arab'?'rtl':'ltr';
          el.className=id.endsWith('-Mong')?'column':'';
          el.textContent=words;
          await document.fonts.ready;
        }, {id:f.id,words});
        assert.equal(await label.textContent(),words);
        const b = await label.boundingBox();
        assert(b && b.width <= 1500 && b.height <= 1100 && b.height>50 && b.width>50);
        await label.screenshot({path:dir+'/'+i+'-'+kind+'.png',omitBackground:true});
      }
    }
    console.log('Rendered',forms.length*4,'full sentences.');
  } finally {await browser.close()}
})();
