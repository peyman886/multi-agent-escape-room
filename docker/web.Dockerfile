# Next.js front-end. Built from the repository root so the documentation pages can embed the real source files
# at build time. Results pages read experiments/results at request time from the volume mounted at /repo.
FROM node:24-slim AS build
WORKDIR /repo
RUN corepack enable
COPY web/package.json web/pnpm-lock.yaml web/pnpm-workspace.yaml ./web/
RUN --mount=type=cache,target=/root/.local/share/pnpm/store cd web && pnpm install --frozen-lockfile
COPY src ./src
COPY tests ./tests
COPY config.json ./
COPY web ./web
WORKDIR /repo/web
# The browser calls the API directly (published on the host); NEXT_PUBLIC_* is inlined at build time.
ARG NEXT_PUBLIC_API_URL=http://localhost:8000
ENV NEXT_TELEMETRY_DISABLED=1 NEXT_PUBLIC_API_URL=${NEXT_PUBLIC_API_URL}
RUN pnpm build

FROM node:24-slim AS run
WORKDIR /app
ENV NODE_ENV=production NEXT_TELEMETRY_DISABLED=1 PORT=3000 HOSTNAME=0.0.0.0 ESCAPE_ROOM_ROOT=/repo
COPY --from=build /repo/web/.next/standalone ./
COPY --from=build /repo/web/.next/static ./.next/static
COPY --from=build /repo/web/src/content ./src/content
COPY --from=build /repo/src /repo/src
EXPOSE 3000
CMD ["node", "server.js"]
