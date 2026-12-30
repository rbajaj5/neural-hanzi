// Use Edge's native shaping and vertical layout, as in ../script_queue/typeset.cjs.
const fs = require('node:fs');
const assert = require('node:assert/strict');
const {chromium} = require(process.argv[2] || 'playwright');
const [sutra, code, noun, silver] = require('./historical.json');
const sources = {
    sutra: sutra.script, code: code.original, silver: silver.script,
    short: sutra.script.split(' ')[1], long: noun.original,
};
fs.mkdirSync('build',{recursive:true});

(async () => {
  const browser = await chromium.launch({channel:'msedge', headless:true});
  try {
    const page = await browser.newPage({viewport:{width:500,height:3200}});
    await page.setContent('<!doctype html><meta charset="utf-8"><style>body{margin:0}main{position:absolute; padding:30px; white-space:pre; writing-mode:vertical-lr;font:200px/1.35 "Mongolian Baiti";color:#132d2c}strong{font-weight:normal;color:#b4452c}</style><main lang="mnc-Mong"></main>');
    const root = page.locator('main');
    const cdp = await page.context().newCDPSession(page);
    await cdp.send('DOM.enable');
    await cdp.send('CSS.enable');
    const {root: doc} = await cdp.send('DOM.getDocument');
    for(const [key,text] of Object.entries(sources)){
      await root.evaluate(async(el,words)=>{
        el.replaceChildren();
        for(const [i,w] of words.split(' ').entries()){
          const span = document.createElement(w.startsWith('ᠵ')?'strong':'span');
          span.textContent=w;
          if(i) el.append(' ');
          el.append(span);
        }
        await document.fonts.ready;
      }, text);
      assert.equal(await root.textContent(),text);
      const {nodeIds} = await cdp.send('DOM.querySelectorAll',{nodeId:doc.nodeId,selector:'main>*'});
      for(const nodeId of nodeIds){
        const {fonts} = await cdp.send('CSS.getPlatformFontsForNode',{nodeId});
        assert(fonts.length && fonts.every(f=>f.familyName==='Mongolian Baiti' && f.glyphCount>0), JSON.stringify(fonts));
      }
      const box = await root.boundingBox();
      assert(box.height<3200 && box.width<500);
      console.log(key,box);
      await root.screenshot({path:'build/'+key+'.png',omitBackground:true});
    }
  } finally {await browser.close();}
})().catch(err=>{console.error(err);process.exitCode=1;});
