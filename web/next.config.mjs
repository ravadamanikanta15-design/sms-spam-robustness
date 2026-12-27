export default {
  experimental: {proxyTimeout: 145000},
  devIndicators: false,
  poweredByHeader: false,
  async rewrites() {
    return [
      {
        source: "/api/:path*",
        destination: "http://127.0.0.1:8123/api/:path*",
      },
    ];
  },
};
