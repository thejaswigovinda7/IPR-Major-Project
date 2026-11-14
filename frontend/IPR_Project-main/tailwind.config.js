/** @type {import('tailwindcss').Config} */
export default {
  content: ['./index.html', './src/**/*.{js,ts,jsx,tsx}'],
  theme: {
    extend: {
      colors: {
        navy: {
          50: '#f0f4fa',
          100: '#d9e2f1',
          200: '#b3c5e3',
          300: '#8ca9d4',
          400: '#5e7fb8',
          500: '#3a5a96',
          600: '#2b4677',
          700: '#1f3459',
          800: '#15233f',
          900: '#0e1a2e',
          950: '#081120',
        },
      },
    },
  },
  plugins: [],
};
