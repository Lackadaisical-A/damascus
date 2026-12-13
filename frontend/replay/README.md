# Damascus replay

[Try the public replay](https://damascus-paul.netlify.app/). The viewer runs from a compact recording. It does not open serial ports, start a camera or send instructions to a robot. The SO-101 scene interpolates recorded telemetry. The four Instant Policy calls are logged decisions from the run, with the recorded prediction markers on the timeline.

Use **Compare takes** to compare the wearer and the recorded run. Drag to orbit or scroll to zoom. **Save skill** stores a local bookmark in this browser. **Share replay** shares just the take and time. The full Studio library holds the original measured demonstrations separately.

## Build and test

Run from the frontend directory with its dependencies installed.

```sh
npm test
npx vite build --config replay/vite.config.mjs
node replay/publish.mjs
```

Publish only `replay/dist` with `replay/functions` as the Netlify Functions directory. Leave DAMASCUS_LOCAL_EXPORT unset. The local export middleware is for recording the film. It is excluded from the public build.

**Build guide** retrieves SO-101 specifications from one public LeRobot guide through String Web Access. Set STRING_API_KEY only in Netlify's secret store for production. Without the secret, readers can open the official guide directly.

**Request a skill** verifies the dedicated listing via the public Whop products API and links to the hosted intake form. No membership information is returned to the browser. Pricing and checkout are managed on Whop. No payments are processed by this viewer.
