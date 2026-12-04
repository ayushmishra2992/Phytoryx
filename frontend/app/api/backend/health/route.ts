import { proxyRoute } from "@/lib/server/gatewayProxy";

export const dynamic = "force-dynamic";
export const maxDuration = 15;
export const { GET, HEAD, POST, PUT, PATCH, DELETE, OPTIONS } = proxyRoute("health");
