// Run against map HTML rendered by Flask, passed as the first argument.
// Uses only Node built-ins; no browser or network access.
const assert = require('node:assert/strict');
const fs = require('node:fs');
const vm = require('node:vm');
const html = fs.readFileSync(process.argv[2], 'utf8');
const code = 'function loadZipBoundary()' + html.split('function loadZipBoundary()')[1].split('// Toggle layer visibility')[0];
async function run(response, precise) {
  const events = [];
  const layers = {};
  const map = {fitBounds: () => events.push('fit')};
  const boundary = {addTo: () => {events.push('draw'); return boundary;}, getBounds: () => ({isValid: () => true})};
  const context = {
    fetch: async () => response,
    L: {geoJSON: () => boundary}, map, layers,
    setLoadingState: () => {},
    finishLayerLoad: (key, state) => events.push(state),
  };
  vm.createContext(context);
  vm.runInContext(code.replace(/if \(!false\)/, `if (!${precise})`) + '; loadZipBoundary();', context);
  await new Promise(resolve => setImmediate(resolve));
  return events;
}
(async () => {
  assert.deepEqual(await run({ok:false}, false), ['unavailable']);
  assert.deepEqual(await run({ok:true,json:async()=>({error:'missing'})}, false), ['unavailable']);
  assert.deepEqual(await run({ok:true,json:async()=>({features:[]})}, false), ['unavailable']);
  const valid = {ok:true,json:async()=>({type:'FeatureCollection',features:[{}]})};
  assert.deepEqual(await run(valid, false), ['draw','fit','loaded']);
  assert.deepEqual(await run(valid, true), ['draw','loaded']);
  console.log('5 map boundary behavior cases passed (HTTP error, source error, empty, area zoom, address zoom).');
})().catch(error => {console.error(error);process.exitCode=1;});
