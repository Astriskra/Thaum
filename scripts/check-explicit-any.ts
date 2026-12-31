import { checkExplicitAny } from '../src/any-policy.js';

const result = checkExplicitAny(process.cwd());
process.stdout.write(`${result.message}\n`);
if (!result.ok) process.exitCode = 1;
