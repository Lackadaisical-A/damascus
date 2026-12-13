import { copyFile,readFile,writeFile,mkdir,readdir } from 'node:fs/promises'
import {fileURLToPath} from 'node:url'
process.chdir(fileURLToPath(new URL('.',import.meta.url)))
const base='dist/licenses/'
await mkdir(base,{recursive:true})
for (const [n,p] of Object.entries({Manrope:'../node_modules/@fontsource-variable/manrope/LICENSE',Atkinson:'../node_modules/@fontsource-variable/atkinson-hyperlegible-mono/LICENSE',Three:'../node_modules/three/LICENSE','SO101-and-urdf-loader':'../../so101_sim/model/LICENSE'}))await copyFile(p,base+n+'.txt')
const u=await readFile('../node_modules/urdf-loader/README.md','utf8')
await writeFile(base+'notices.txt','SO-101 model from TheRobotStudio/SO-ARM100. Meshes displayed in custom materials.\nURDF Loader\n'+u.slice(u.indexOf('# LICENSE')))
await writeFile('dist/_headers',["/*","  Referrer-Policy: no-referrer","  X-Content-Type-Options: nosniff","  Permissions-Policy: camera=(), microphone=(), geolocation=(), serial=(), usb=()","  Content-Security-Policy: default-src 'self'; object-src 'none'; frame-ancestors 'none'; style-src 'self' 'unsafe-inline'; img-src 'self' data: blob:; base-uri 'none'; form-action 'none'","/assets/*","  Cache-Control: public,max-age=31536000,immutable"].join('\n'))
for(const p of await readdir('dist',{recursive:true,withFileTypes:true})){
 if(p.isDirectory())continue
 if(!(/(\.css|\.stl|\.woff2|\.js|\.html|\.txt|_headers)$/.test(p.name)))throw Error('Unexpected file '+p.name)
 if(p.name.endsWith('.js')&&/sk_live_|localhost:|127\.0\.0\.1|local-export|STRING_API_KEY|WHOP_API_KEY|C:\\Users/i.test(await readFile(p.parentPath+'/'+p.name,'utf8')))throw Error('Private strings in bundle')
}
