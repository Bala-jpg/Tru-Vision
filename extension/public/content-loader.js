// TruVision MV3 Content Script Loader
// Content scripts in Manifest V3 execute as classic scripts.
// This loader dynamically imports the Vite-bundled ES module into the extension's isolated world.
;(async () => {
  try {
    const src = chrome.runtime.getURL('content.js')
    console.log('[TruVision] Injecting content script module from:', src)
    await import(src)
    console.log('[TruVision] Content script module loaded successfully.')
  } catch (err) {
    console.error('[TruVision] Failed to load content script module:', err)
  }
})()
