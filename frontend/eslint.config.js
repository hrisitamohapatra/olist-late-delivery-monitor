// ESLint 10 flat config.
//
// Type-aware linting is switched on (`recommendedTypeChecked`), which is the
// reason TypeScript is pinned to 6.0.3: typescript-eslint 8.74.0 declares
// `typescript: ">=4.8.4 <6.1.0"`, so it cannot run against TypeScript 7.
// That trade is recorded in docs/decisions.md - type-aware rules catch
// floating promises and unsafe `any` flowing out of `fetch`, which is
// exactly the class of bug a dashboard talking to an API makes.

import js from '@eslint/js';
import tseslint from 'typescript-eslint';
import reactHooks from 'eslint-plugin-react-hooks';

export default tseslint.config(
  {
    ignores: ['dist/**', 'node_modules/**', 'coverage/**'],
  },

  js.configs.recommended,
  tseslint.configs.recommendedTypeChecked,

  {
    languageOptions: {
      parserOptions: {
        // Lets the rules read the real types rather than guessing from
        // syntax. Slower, and worth it.
        projectService: true,
        tsconfigRootDir: import.meta.dirname,
      },
    },
  },

  // The hooks rules catch conditionally-called hooks and missing dependency
  // arrays: bugs that typecheck cleanly and then misbehave at runtime.
  //
  // Note `configs.flat`. In this plugin `configs['recommended-latest']` is
  // still the old eslintrc shape, with `plugins` as an array of strings,
  // which ESLint 10 rejects outright. `configs.flat` is a namespace holding
  // the flat-config versions of the same presets.
  reactHooks.configs.flat['recommended-latest'],

  {
    files: ['**/*.{ts,tsx}'],
    rules: {
      // An unused variable prefixed with _ is an intentional placeholder,
      // usually an ignored callback argument.
      '@typescript-eslint/no-unused-vars': [
        'error',
        { argsIgnorePattern: '^_', varsIgnorePattern: '^_' },
      ],
    },
  },

  {
    // The config files themselves are not part of the typed project in the
    // same way, and type-aware rules on them add noise without finding bugs.
    files: ['eslint.config.js', 'vite.config.ts'],
    ...tseslint.configs.disableTypeChecked,
  },
);
