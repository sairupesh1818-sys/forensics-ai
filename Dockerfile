FROM node:22-alpine
WORKDIR /app
COPY package.json serve.js index.html styles.css app.js api-detector.js charts.js forensics-engine.js history-store.js ml-classifier.js universal-manipulation.js ml-model.json ./
COPY samples ./samples
ENV NODE_ENV=production
ENV HOST=0.0.0.0
ENV PORT=4173
EXPOSE 4173
CMD ["node", "serve.js"]
