// The project key: checked here before anything is sent, as the API checks it.

export const KEY_MIN = 1;
export const KEY_MAX = 2147483647;
export const DEFAULT_KEY = '156';

export function validateKey(raw) {
  const text = String(raw ?? '').trim();
  if (!text) return { error: 'Enter a project key, such as 156.' };
  if (!/^\d{1,10}$/.test(text) || Number(text) < KEY_MIN || Number(text) > KEY_MAX) {
    return { error: `The project key must be a whole number from ${KEY_MIN} to ${KEY_MAX}.` };
  }
  return { key: Number(text) };
}
