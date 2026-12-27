FROM node:22-alpine AS build
WORKDIR /ui
COPY package.json package-lock.json ./
RUN npm ci
COPY . .
ARG NEXT_PUBLIC_API_URL=http://localhost:8000
ENV NEXT_PUBLIC_API_URL=$NEXT_PUBLIC_API_URL
RUN npm run build

FROM node:22-alpine
WORKDIR /ui
COPY --from=build /ui/.next/standalone ./
COPY --from=build /ui/.next/static ./.next/static
EXPOSE 3000
CMD ["node", "server.js"]
