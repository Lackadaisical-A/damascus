import { defineConfig } from 'vite'
import { fileURLToPath } from 'node:url'
import { join,resolve } from 'node:path'
import { writeFile, mkdir } from 'node:fs/promises'
const here=fileURLToPath(new URL('.', import.meta.url))
const record=process.env.DAMASCUS_LOCAL_EXPORT==='1'
const dest=resolve(here,'../../.runtime/film/renders')
export default defineConfig({
  root:here,base:'./',publicDir:false,build:{outDir:'dist',target:'es2022'},
  server:{host:'127.0.0.1',port:4197,strictPort:true,fs:{allow:[resolve(here,'..'), resolve(here,'../../so101_sim/model')]}},
  define:{__RECORD__:JSON.stringify(record)},
  plugins:[{name:'local-film-export',apply:'serve',configureServer(server){
    if(!record)return
    server.middlewares.use('/local-export',async(req,res)=>{
      const match=/^\/(reel|test)\/([0-9]{4})\.jpg$/.exec(req.url)
      if(!match||req.headers.origin!=='http://127.0.0.1:4197'||req.method!=='POST'||req.headers['content-type']!=='image/jpeg'){res.writeHead(403).end();return}
      let count=0;const bytes=[]
      for await (const chunk of req){count+=chunk.length;if(count>3000000){res.writeHead(413).end();return}bytes.push(chunk)}
      await mkdir(join(dest,match[1]),{recursive:true})
      await writeFile(join(dest,match[1],match[2]+'.jpg'),Buffer.concat(bytes))
      res.writeHead(204).end()
    })
  }}]
})
