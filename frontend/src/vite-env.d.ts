/// <reference types="vite/client" />

/**
 * Declaring the environment variables this app reads.
 *
 * Vite's own `ImportMetaEnv` carries an index signature that returns `any`,
 * so `import.meta.env.VITE_API_BASE_URL` typechecks as `any` and quietly
 * poisons whatever it is assigned to. ESLint's `no-unsafe-assignment` caught
 * exactly that in `src/api/client.ts` - which is the argument for type-aware
 * linting in one line.
 *
 * `string | undefined`, because an unset variable really is undefined and
 * the `??` fallback in client.ts is doing real work.
 *
 * Only addresses belong here. Anything prefixed `VITE_` is inlined into the
 * built JavaScript and shipped to the browser in clear text, so **no secret
 * may ever be read through this interface.**
 */
interface ImportMetaEnv {
  readonly VITE_API_BASE_URL?: string | undefined;
}

interface ImportMeta {
  readonly env: ImportMetaEnv;
}
