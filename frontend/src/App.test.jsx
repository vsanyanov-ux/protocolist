import { render, screen } from '@testing-library/react';
import App from './App';
import { beforeEach, expect, test } from 'vitest';

beforeEach(() => {
  localStorage.clear();
});

test('renders the login screen when there is no stored password', async () => {
  render(<App />);
  // The app renders a loading state first, then falls back to the auth screen
  // because no password is stored in localStorage.
  expect(await screen.findByText(/Вход в систему/i)).toBeInTheDocument();
});

test('renders the Приложение title when a password is stored', async () => {
  localStorage.setItem('protocolist_password', 'test-password');
  render(<App />);
  // With a stored password the app shows the main screen; network errors must
  // not prevent the UI from rendering.
  expect(await screen.findByText(/Протоколист/i)).toBeInTheDocument();
});
