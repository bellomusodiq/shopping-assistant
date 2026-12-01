# Shopping assistant — deployment workspace

This folder is the complete app workspace. The Flask API serves the React site
and `/api` routes from one DigitalOcean App Platform service. It has no `demo/`
or `experiments/` source tree.

## Deploy

1. Put the contents of this folder at the root of a GitHub repository and push
   the branch you want to deploy. Keep the ONNX model and catalog files in the
   repository; the service image needs them at build time.
2. In `app.yaml`, replace `YOUR_GITHUB_USER/YOUR_REPOSITORY` and set `branch` to
   that repository and branch.
3. Create the App Platform app from `app.yaml`, or run `doctl apps create
   --spec app.yaml` after authenticating `doctl`.
4. When the deployment is live, open the app URL and check `/api/health`.

The included catalog contains 100,000 products and uses SQLite FTS5. The
compressed SQLite SQL seed is `catalog-seed.sql.gz`; the deployable index is
`catalog-100k.sqlite`.

Session and cart data use local SQLite storage. App Platform's local filesystem
is ephemeral, so that data may reset when the service is replaced or redeployed.
This package is for the shopping demo; checkout does not place orders, and
catalog prices and availability are a snapshot.
