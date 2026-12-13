import { useEffect, useRef, useState } from 'react'
import * as T from 'three'
import { OrbitControls } from 'three/addons/controls/OrbitControls.js'
import { RoundedBoxGeometry } from 'three/addons/geometries/RoundedBoxGeometry.js'
import { loadSO101, setRobotPose, disposeModel } from './robot/so101'
import {
  START,
  markerRight,
  type Mode,
  type Preview,
  type Workspace,
} from './config'

type Props = {
  ring?: number[]
  peg?: number[]
  support?: number[]
  closeup?: boolean
  twin?: boolean
  reviewing?: boolean
  floor?: number
  workspace?: Workspace
  pose?: number[]
  goal?: number[] | null
  block?: number[]
  blockYaw?: number
  tray?: number[]
  mode?: Mode
  reset: number
  prediction?: Preview | null
  cursor?: number
  points?: number[][] | null
}
const V = T.Vector3

function matTexture() {
  const canvas = document.createElement('canvas')
  canvas.width = canvas.height = 2048
  const g = canvas.getContext('2d')!
  g.fillStyle = '#767e90'
  g.fillRect(0, 0, 2048, 2048)
  for (let i = 0; i < 2048; i += 32) {
    g.lineWidth = i % 128 === 0 ? 1.6 : 1
    g.strokeStyle = i % 128 === 0 ? '#616a7e' : '#6a7486'
    g.beginPath()
    g.moveTo(i, 0)
    g.lineTo(i, 2048)
    g.moveTo(0, i)
    g.lineTo(2048, i)
    g.stroke()
  }
  for (let i = 0; i < 2048; i += 128)
    for (let j = 0; j < 2048; j += 128) {
      g.fillStyle = '#b9bec6'
      g.fillRect(i - 7, j - 1, 14, 2)
      g.fillRect(i - 1, j - 7, 2, 14)
    }
  const tex = new T.CanvasTexture(canvas)
  tex.anisotropy = 4
  tex.wrapT = tex.wrapS = T.RepeatWrapping
  tex.repeat.set(2, 2)
  tex.colorSpace = T.SRGBColorSpace
  return tex
}

export default function Scene(props: Props) {
  const container = useRef<HTMLDivElement>(null)
  const current = useRef(props)
  const [issue, setIssue] = useState('')
  useEffect(() => {
    current.current = props
  }, [props])
  const twin = !!props.twin
  const closeup = !!props.closeup
  const tableZ = props.floor ?? 0
  const railHomeY = (props.workspace?.travel ?? 0) / 1000
  const markerX = 0.0388353 + (props.workspace?.forward ?? 0) / 1000
  const markerY = -(props.workspace ? markerRight(props.workspace) : 150) / 1000
  const side = (props.workspace?.marker_mm ?? 80) / 1000
  const rise = (props.workspace?.screen_mm ?? 0) / 1000
  const markerYaw = ((props.workspace?.yaw ?? 0) * Math.PI) / 180
  useEffect(() => {
    const el = container.current!
    const abort = new AbortController()
    let renderer: T.WebGLRenderer
    try {
      renderer = new T.WebGLRenderer({
        alpha: true,
        antialias: true,
        powerPreference: 'high-performance',
      })
    } catch {
      setIssue(
        'WebGL 2 unavailable. Enable graphics acceleration to see the arm.',
      )
      return
    }
    renderer.setPixelRatio(Math.min(1.75, devicePixelRatio))
    renderer.shadowMap.enabled = !twin
    renderer.shadowMap.type = T.PCFShadowMap
    renderer.toneMapping = T.ACESFilmicToneMapping
    renderer.toneMappingExposure = twin ? 1.02 : 1.08
    el.appendChild(renderer.domElement)
    const scene = new T.Scene()
    const camera = new T.PerspectiveCamera(twin ? 32 : 33, 1, 0.004, 5)
    camera.up.set(0, 0, 1)
    const controls = new OrbitControls(camera, renderer.domElement)
    controls.enablePan = !twin
    controls.zoomToCursor = !twin
    controls.maxPolarAngle = 1.51
    controls.minDistance = twin ? 0.27 : 0.14
    controls.maxDistance = 1.75
    renderer.domElement.title =
      'Drag to orbit · Scroll to zoom · Double-click to reset'
    let dirty = true
    const resize = () => {
      const { clientWidth: w, clientHeight: h } = el
      if (w <= 0 || h <= 0) return
      renderer.setSize(w, h)
      camera.aspect = w / h
      camera.fov = twin
        ? Math.max(32, 41 / camera.aspect)
        : Math.max(32, 45 / camera.aspect)
      camera.updateProjectionMatrix()
      dirty = true
    }
    const observer = new ResizeObserver(resize)
    observer.observe(el)
    resize()
    let reset = -1,
      reviewing = !!props.reviewing
    function home() {
      controls.target.set(0.125, -0.018, (twin ? 0.139 : 0.092) + tableZ * 0.49)
      // Include the near edge of the tray when the base sits above the table.
      const drop = twin && reviewing ? Math.max(0, -tableZ) : 0
      if (twin && reviewing)
        controls.target.set(0.16, -0.018, 0.103 + tableZ * 0.68 - drop * 0.12)
      const scale = 1 + Math.abs(tableZ) * 1.68 + drop * 1.15
      camera.position
        .copy(controls.target)
        .add(
          (reviewing
            ? twin
              ? new V(0.65, 0.35, 0.421)
              : new V(0.464, -0.39, 0.486)
            : twin
              ? new V(0.19, -0.69, 0.224)
              : tableZ < -0.03
                ? new V(-0.035, -0.664, 0.42)
                : new V(-0.035, -0.59, 0.55)
          ).multiplyScalar(scale),
        )
      if (closeup) {
        // Look across the closing axis so the two pads stay distinguishable.
        controls.target.set(0.23, 0.038, tableZ + 0.071)
        camera.position.copy(controls.target).add(new V(0.163, -0.325, 0.234))
      }
      controls.update()
      dirty = true
    }
    home()
    renderer.domElement.addEventListener('dblclick', home, {
      signal: abort.signal,
    })
    controls.addEventListener('change', () => {
      dirty = true
    })
    scene.add(
      new T.HemisphereLight(
        twin ? 0xe8dcff : 0xeaf1ff,
        twin ? 0x6a3b9e : 0x8d8493,
        twin ? 1.5 : 1.25,
      ),
    )
    const light = new T.DirectionalLight(
      twin ? 0xfbe3ff : 0xfff6e9,
      twin ? 2.6 : 2.8,
    )
    light.position.set(-0.36, -0.38, 0.88)
    light.castShadow = !twin
    Object.assign(light.shadow.camera, {
      top: 0.6,
      bottom: -0.6,
      right: 0.65,
      left: -0.65,
      near: 0.05,
      far: 2.5,
    })
    light.shadow.mapSize.set(2048, 2048)
    light.shadow.bias = -0.00015
    light.shadow.normalBias = 0.0004
    light.shadow.radius = 5
    const rim = new T.DirectionalLight(
      twin ? 0x9950ff : 0xc6d6ff,
      twin ? 5 : 1.4,
    )
    rim.position.set(0.3, 0.7, 0.3)
    const kick = new T.DirectionalLight(
      twin ? 0xff79ce : 0xeaf5ff,
      twin ? 2.1 : 0.7,
    )
    kick.position.set(0.6, -0.4, 0.3)
    scene.add(light, rim, kick)
    let block: T.Mesh | undefined,
      tray: T.Group | undefined,
      texture: T.Texture | undefined
    const dark = new T.MeshStandardMaterial({
      color: twin ? 0x382345 : 0x191a1f,
      roughness: 0.49,
      metalness: 0.26,
      fog: false,
    })
    const shell = new T.MeshStandardMaterial({
      color: twin ? 0xc39afc : 0xe9e6e5,
      roughness: 0.42,
      metalness: 0.16,
      emissive: twin ? 0x4c147c : 0x000000,
      emissiveIntensity: 0.6,
      fog: false,
    })
    const parts: [T.Mesh, T.Material][] = []
    const mask = new T.MeshBasicMaterial({ color: 0x242330 })
    const depthMaterial = new T.ShaderMaterial({
      vertexShader: `varying float d;
        void main(){
          vec4 viewPosition = modelViewMatrix * vec4(position,1.);
          d = -viewPosition.z;
          gl_Position = projectionMatrix * viewPosition;
        }`,
      fragmentShader: `varying float d;
        void main(){
          float z = clamp((d-.45)/.87,0.,1.);
          vec3 a=mix(vec3(.065,.035,.19),vec3(.48,.13,.50),smoothstep(.0,.44,z));
          vec3 b=mix(a,vec3(.97,.35,.28),smoothstep(.44,.74,z));
          gl_FragColor=vec4(mix(b,vec3(1.,.96,.59),smoothstep(.74,1.,z)),1.);
        }`,
    })
    if (twin) {
      const grid = new T.GridHelper(2, 50, 0x794893, 0x593769)
      grid.material.transparent = true
      grid.material.opacity = 0.46
      grid.rotation.x = Math.PI / 2
      grid.position.z = tableZ
      scene.add(grid)
      scene.fog = new T.FogExp2(0x1a1524, 1.32)
      const base = new T.Mesh(
        new T.RingGeometry(0.109, 0.11, 96),
        new T.MeshBasicMaterial({
          color: 0xb377fa,
          transparent: true,
          opacity: 0.55,
        }),
      )
      base.position.set(0.018, 0, 0.0002)
      scene.add(base)
    } else {
      texture = matTexture()
      const floor = new T.Mesh(
        new T.PlaneGeometry(3.2, 3.2),
        new T.MeshStandardMaterial({ map: texture, roughness: 0.86 }),
      )
      floor.receiveShadow = true
      floor.position.z = tableZ - 0.0002
      scene.add(floor)
      const box = (size: number[], color: number, r = 0.002) => {
        const m = new T.Mesh(
          new RoundedBoxGeometry(size[0], size[1], size[2], 3, r),
          new T.MeshStandardMaterial({
            color,
            roughness: 0.52,
            metalness: 0.04,
          }),
        )
        m.castShadow = m.receiveShadow = true
        return m
      }
      block = box([0.036, 0.036, 0.036], 0xff6c13, 0.0022)
      tray = new T.Group()
      const bottom = box([0.115, 0.1, 0.008], 0x1b9dae, 0.002)
      bottom.position.z = 0.004
      tray.add(bottom)
      for (const side of [-1, 1]) {
        const a = box([0.005, 0.1, 0.024], 0x32bfcc),
          b = box([0.115, 0.005, 0.024], 0x32bfcc)
        a.position.set(0.055 * side, 0, 0.012)
        b.position.set(0, 0.048 * side, 0.012)
        tray.add(a, b)
      }
      const base = box([0.13, 0.14, 0.005], 0x373943)
      base.position.set(0.016, 0, 0)
      scene.add(block, tray, base)
      for (const x of [-0.034, 0.065])
        for (const y of [-0.057, 0.057]) {
          const bolt = new T.Mesh(
            new T.CylinderGeometry(0.003, 0.003, 0.002, 16),
            dark,
          )
          bolt.rotation.x = Math.PI / 2
          bolt.position.set(x, y, 0.003)
          scene.add(bolt)
        }
      const border = side * (rise ? 4 / 3 : 1.25)
      const thickness = rise || 0.001
      const label = box(
        [border, border, thickness],
        0xffffff,
        Math.min(0.0002, thickness / 4),
      )
      label.position.set(markerX, markerY, tableZ + thickness / 2)
      const marker = new T.TextureLoader().load('/api/marker.svg', () => {
        dirty = true
      })
      marker.magFilter = T.NearestFilter
      const print = new T.Mesh(
        new T.PlaneGeometry(side, side),
        new T.MeshBasicMaterial({ map: marker, transparent: true }),
      )
      print.position.set(markerX, markerY, tableZ + thickness + 0.0001)
      print.rotation.z = label.rotation.z = markerYaw
      scene.add(label, print)
      scene.traverse((obj) => {
        if (obj instanceof T.Mesh && obj !== block && obj.parent !== tray)
          parts.push([obj, obj.material])
      })
    }
    // Fixed carriage illustration only. Camera and policy use the measured base height.
    if (tableZ < -0.045) {
      const support = (
        size: [number, number, number],
        pos: [number, number, number],
        color: number,
      ) => {
        const material = new T.MeshStandardMaterial({
          color,
          roughness: 0.48,
          metalness: 0.39,
          transparent: twin,
          opacity: twin ? 0.38 : 1,
          fog: false,
        })
        const mesh = new T.Mesh(
          new RoundedBoxGeometry(...size, 2, 0.0016),
          material,
        )
        mesh.position.set(...pos)
        mesh.castShadow = mesh.receiveShadow = !twin
        if (!twin) parts.push([mesh, material])
        scene.add(mesh)
      }
      const steel = twin ? 0x755897 : 0x333844
      const accent = twin ? 0xa688e9 : 0x3ab1b5
      support([0.11, 0.138, 0.011], [0.016, 0, -0.008], steel)
      // The camera is in the arm frame. The fixed rail and table marker
      // therefore shift together when the parked offset changes.
      const halfSpan = Math.max(0.25, Math.abs(railHomeY) + 0.1)
      support([0.032, halfSpan * 2, 0.024], [-0.028, railHomeY, -0.026], steel)
      support([0.003, halfSpan * 2, 0.004], [-0.012, railHomeY, -0.024], accent)
      support([0.004, 0.003, 0.022], [-0.011, railHomeY, -0.026], 0xe4b8ff)
      for (const sign of [-1, 1]) {
        const footY = railHomeY + sign * (halfSpan - 0.015)
        support(
          [0.041, 0.027, -tableZ - 0.036],
          [-0.028, footY, (tableZ - 0.036) / 2],
          steel,
        )
        support([0.076, 0.043, 0.009], [-0.028, footY, tableZ + 0.004], accent)
      }
    }
    let robot: Awaited<ReturnType<typeof loadSO101>> | undefined
    loadSO101(abort.signal)
      .then((model) => {
        if (abort.signal.aborted) {
          disposeModel(model)
          return
        }
        robot = model
        model.traverse((obj) => {
          if (!(obj instanceof T.Mesh)) return
          const servo = obj.userData.motor
          obj.material = servo ? dark : shell
          obj.castShadow = obj.receiveShadow = true
          parts.push([obj, obj.material])
          if (twin && !servo) {
            const edges = new T.LineSegments(
              new T.EdgesGeometry(obj.geometry, 45),
              new T.LineBasicMaterial({
                color: 0xe5b8ff,
                transparent: true,
                opacity: 0.25,
                fog: false,
              }),
            )
            obj.add(edges)
          }
        })
        scene.add(model)
        dirty = true
      })
      .catch(() => {
        if (!abort.signal.aborted)
          setIssue('The SO-101 model could not load. Refresh to retry.')
      })
    const clouds = (twin ? [0xff9a49, 0x63e3ec] : []).map((color) => {
      const geometry = new T.BufferGeometry()
      geometry.setAttribute(
        'position',
        new T.BufferAttribute(new Float32Array(256 * 3), 3),
      )
      const dots = new T.Points(
        geometry,
        new T.PointsMaterial({
          color,
          size: 0.004,
          transparent: true,
          opacity: 0.88,
          fog: false,
        }),
      )
      dots.frustumCulled = false
      scene.add(dots)
      return dots
    })
    const trace = new T.Group()
    scene.add(trace)
    let traceSource: Preview | null | undefined
    let stamp = '',
      raf = 0
    const cursor = new T.Mesh(
      new T.SphereGeometry(0.0055, 12, 10),
      new T.MeshBasicMaterial({
        color: 0xffffff,
        depthTest: false,
        transparent: true,
        fog: false,
      }),
    )
    cursor.visible = false
    cursor.renderOrder = 4
    scene.add(cursor)
    const gap = new T.Line(
      new T.BufferGeometry().setAttribute(
        'position',
        new T.Float32BufferAttribute(new Float32Array(6), 3),
      ),
      new T.LineDashedMaterial({
        color: 0xffc56e,
        dashSize: 0.008,
        gapSize: 0.004,
        transparent: true,
        depthTest: false,
        fog: false,
      }),
    )
    gap.frustumCulled = false
    gap.renderOrder = 5
    scene.add(gap)
    // Lathed cross sections of PAUL_Stack.3mf in millimetres.
    function turned(profile: number[][], color: number) {
      const shape = new T.LatheGeometry(
        profile.map(([r, z]) => new T.Vector2(r / 1000, z / 1000)), 96,
      )
      const node = new T.Mesh(shape, new T.MeshStandardMaterial({
        color, roughness: 0.34, metalness: 0.23, emissive: color,
        emissiveIntensity: 0.26, side: T.DoubleSide,
      }))
      node.rotation.x = Math.PI / 2
      node.visible = false
      scene.add(node)
      return node
    }
    const roll = turned([
      [16,0],[19.5,0],[20,0.5],[20,1.4],[18,3.4],[18,6.1],[17.7,6.5],
      [18,6.9],[18,8.6],[17.7,9],[18,9.4],[18,11.1],[17.7,11.5],[18,11.9],
      [18,14.8],[18.8,15.6],[18.8,16.6],[17.6,18],[14.6,18],[14,17.4],[14,2],[16,0],
    ], 0xffa83e)
    const post = turned([
      [0,0],[44.4,0],[45,0.6],[45,4],[43,6],[12.5,6],[8,12],[8,62],[3.1,74.5],[1,76],[0,76],
    ], 0x53dbc0)
    const pedestal = turned([[0,0],[39,0],[39,1],[0,1]], 0x977bb3)
    const clearTrace = () => {
      while (trace.children.length) {
        const node = trace.children[0] as T.Line
        node.geometry.dispose()
        ;(node.material as T.Material).dispose()
        trace.remove(node)
      }
    }
    function tick() {
      raf = requestAnimationFrame(tick)
      const p = current.current
      if (p.reset !== reset || reviewing !== !!p.reviewing) {
        reset = p.reset
        reviewing = !!p.reviewing
        for (const cloud of clouds)
          cloud.material.size = reviewing ? 0.007 : 0.004
        home()
      }
      const key = JSON.stringify([
        p.pose,
        p.goal,
        p.block,
        p.blockYaw,
        p.ring,
        p.peg,
        p.support,
        p.tray,
        p.mode,
        p.points,
        p.cursor,
      ])
      if (key === stamp && !dirty && traceSource === p.prediction) return
      stamp = key
      dirty = false
      roll.visible = !!p.ring
      post.visible = !!p.peg
      pedestal.visible = !!p.support && p.support[2] > tableZ + 0.001
      if (p.support) {
        pedestal.position.set(p.support[0], p.support[1], tableZ)
        pedestal.scale.y = Math.max(0, (p.support[2] - tableZ) * 1000)
      }
      if (p.ring) roll.position.fromArray(p.ring)
      if (p.peg) post.position.fromArray(p.peg)
      if (robot) setRobotPose(robot, p.goal || p.pose || START)
      clouds.forEach((dots, i) => {
        const coords = p.points?.[i]
        dots.visible = coords?.length === 768
        if (!dots.visible || !coords) return
        const position = dots.geometry.getAttribute('position')
        for (let j = 0; j < coords.length; j++)
          position.array[j] = coords[j] / 1000
        position.needsUpdate = true
      })
      if (block && tray) {
        block.position.fromArray(p.block ?? [0.159, -0.069, 0.019])
        if (p.block?.length === 7) block.quaternion.fromArray(p.block, 3)
        else block.rotation.set(0, 0, p.blockYaw ?? 0)
        tray.position.set(p.tray?.[0] ?? 0.166, p.tray?.[1] ?? 0.086, tableZ)
        parts.forEach(([obj, material]) => {
          obj.material = p.mode === 'mask' ? mask : material
        })
        scene.overrideMaterial = p.mode === 'depth' ? depthMaterial : null
      }
      if (twin && traceSource !== p.prediction) {
        clearTrace()
        traceSource = p.prediction
        if (traceSource) {
          const { frames, origin } = traceSource
          const taught = !traceSource.ring && frames[0]?.time !== undefined
          const color = taught ? 0xd6a6ff : 0x84ffe5
          const vertices = frames.map((f) => new V().fromArray(f.xyz))
          const path = new T.Line(
            new T.BufferGeometry().setFromPoints(
              origin ? [new V().fromArray(origin), ...vertices] : vertices,
            ),
            new T.LineBasicMaterial({
              color,
              fog: false,
              transparent: true,
              opacity: 0.8,
              depthTest: false,
            }),
          )
          path.renderOrder = 2
          trace.add(path)
          const geometry = new T.BufferGeometry().setFromPoints(vertices)
          geometry.setAttribute(
            'color',
            new T.Float32BufferAttribute(
              frames.flatMap((f) =>
                new T.Color(
                  f.reachable === false || f.estimated ? 0xff7547 : color,
                ).toArray(),
              ),
              3,
            ),
          )
          const dots = new T.Points(
            geometry,
            new T.PointsMaterial({
              vertexColors: true,
              size: traceSource.ring ? 0.0025 : taught ? 0.006 : 0.009,
              transparent: true,
              depthTest: false,
              fog: false,
            }),
          )
          dots.renderOrder = 3
          trace.add(dots)
        }
      }
      const selected = p.prediction?.frames[(p.cursor ?? 0) - 1]
      const check = p.prediction?.check
      const endpoints =
        selected?.gap ??
        (selected?.time != null && p.cursor === check?.closeIndex
          ? check?.gap
          : undefined)
      gap.visible = endpoints?.length === 6
      if (gap.visible && endpoints) {
        const pos = gap.geometry.getAttribute('position')
        pos.array.set(endpoints)
        pos.needsUpdate = true
        gap.computeLineDistances()
      }
      const position = selected?.xyz ?? p.prediction?.origin
      cursor.visible = !!position
      if (position) {
        cursor.position.fromArray(endpoints ?? position)
        cursor.material.color.setHex(
          selected?.reachable === false ? 0xff7547 : 0xffffff,
        )
      }
      renderer.render(scene, camera)
    }
    tick()
    return () => {
      abort.abort()
      cancelAnimationFrame(raf)
      observer.disconnect()
      controls.dispose()
      clearTrace()
      gap.geometry.dispose()
      gap.material.dispose()
      scene.traverse((node) => {
        if (node instanceof T.LineSegments) {
          node.geometry.dispose()
          node.material.dispose()
        }
      })
      disposeModel(scene)
      texture?.dispose()
      dark.dispose()
      shell.dispose()
      mask.dispose()
      depthMaterial.dispose()
      clouds.forEach((dots) => {
        dots.geometry.dispose()
        dots.material.dispose()
      })
      for (const [, material] of parts) {
        if (material instanceof T.MeshBasicMaterial) material.map?.dispose()
        material.dispose()
      }
      light.shadow.dispose()
      renderer.dispose()
      renderer.domElement.remove()
    }
  }, [twin, closeup, tableZ, markerX, markerY, railHomeY, side, rise, markerYaw])
  return (
    <div className="scene" ref={container}>
      {issue && <p className="sceneError">{issue}</p>}
    </div>
  )
}
