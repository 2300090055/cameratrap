// UI click-through: start the server, then `mkdir -p screenshots && node scripts/e2e_ui.js` (needs: npm i playwright)
const { chromium } = require('playwright');
const fs = require('fs');
(async () => {
  const b = await chromium.launch(); const p = await b.newPage({ viewport: { width: 1440, height: 950 }, acceptDownloads: true });
  const errs = []; p.on('console', m => { if (m.type() === 'error') errs.push(m.text()); }); p.on('pageerror', e => errs.push('PAGEERR ' + e.message));
  p.on('response', r => { if (r.status() >= 400) errs.push(`HTTP ${r.status()} ${r.url()}`); });
  const shot = async n => p.screenshot({ path: `./screenshots/${n}.png`, fullPage: true });
  await p.goto('http://127.0.0.1:8000/'); await p.waitForTimeout(1500); await shot('01-overview');
  await p.goto('http://127.0.0.1:8000/#analyze'); await p.waitForTimeout(800);
  await p.selectOption('#sSpecies', 'zebra'); await p.fill('#sCount', '3'); await p.click('#sampleBtn');
  await p.waitForSelector('#gallery .tile'); await p.waitForTimeout(800); await shot('02-sample');
  await p.click('#statusFilter button[data-f=auto]'); await p.click('#statusFilter button[data-f=all]');
  const tiles = await p.$$('#gallery .tile'); await tiles[tiles.length - 1].click(); await p.waitForTimeout(500);
  await p.click('#mExplain'); await p.waitForTimeout(1500); await shot('03-modal');
  await p.selectOption('#mLabel', 'zebra'); await p.click('#mConfirm'); await p.waitForTimeout(600);
  await p.click('#mClose');
  for (const f of ['csv', 'json', 'megadetector']) { const [d] = await Promise.all([p.waitForEvent('download'), p.click(`[data-export=${f}]`)]); console.log('download', d.suggestedFilename()); }
  await p.fill('#fLimit', '20'); await p.click('#fixtureBtn'); await p.waitForTimeout(4000); await shot('04-fixture');
  const dir = require('path').resolve(__dirname, '../data/fixtures/images') + '/'; const files = fs.readdirSync(dir).filter(f => f.startsWith('S07')).slice(0, 6).map(f => dir + f);
  await p.setInputFiles('#fileInput', files); await p.click('#uploadBtn'); await p.waitForTimeout(3000);
  console.log('batch title', await p.textContent('#batchTitle'));
  await p.click('#refreshBatches'); await p.waitForTimeout(500);
  await p.click('#deleteBatch'); await p.waitForTimeout(800);
  await p.goto('http://127.0.0.1:8000/#reference'); await p.waitForTimeout(1500); await shot('05-reference');
  await p.goto('http://127.0.0.1:8000/#assurance'); await p.waitForTimeout(800);
  await p.click('#runNT'); await p.waitForSelector('.nt', { timeout: 60000 }); await p.waitForTimeout(1500);
  await p.click('#faultBtn'); await p.waitForTimeout(500);
  await p.selectOption('#flCond', { index: 1 }).catch(() => {});
  await shot('06-assurance');
  await p.click('#restoreBtn'); await p.waitForTimeout(500); console.log('drill', (await p.textContent('#drillOut')).slice(0, 60));
  await p.goto('http://127.0.0.1:8000/#evidence'); await p.waitForTimeout(1200);
  await p.click('#verifyBtn'); await p.waitForTimeout(1500); await p.click('#validateBtn'); await p.waitForTimeout(800);
  await p.click('#splitFilter button[data-s=test]'); await p.waitForTimeout(800);
  const docBtn = await p.$('[data-doc]'); if (docBtn) { await docBtn.click(); await p.waitForTimeout(500); }
  await shot('07-evidence');
  await p.goto('http://127.0.0.1:8000/#reports'); await p.waitForTimeout(800); await p.click('#genReports'); await p.waitForTimeout(1500);
  const [d2] = await Promise.all([p.waitForEvent('download'), p.click('[data-dl]')]); console.log('report dl', d2.suggestedFilename());
  await shot('08-reports');
  await p.goto('http://127.0.0.1:8000/#settings'); await p.waitForTimeout(800);
  await p.fill('[name=abstain_threshold]', '0.6'); await p.click('#saveCfg'); await p.waitForTimeout(600);
  await p.fill('[name=abstain_threshold]', '2'); await p.click('#saveCfg'); await p.waitForTimeout(600);
  console.log('toasts', await p.$$eval('.toast', t => t.map(x => x.textContent)));
  await p.click('#resetCfg'); await p.waitForTimeout(600); await shot('09-settings');
  await p.click('#themeToggle'); await p.goto('http://127.0.0.1:8000/#overview'); await p.waitForTimeout(1200); await shot('10-dark');
  await p.setViewportSize({ width: 390, height: 844 }); await p.waitForTimeout(500); await shot('11-mobile');
  console.log('ERRORS', JSON.stringify(errs, null, 1)); await b.close();
})();
