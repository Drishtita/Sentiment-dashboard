terraform {
  required_providers {
    docker = {
      source = "kreuzwerker/docker"
      version = "~> 3.8.0"
    }
  }
}

provider "docker" {}

resource "docker_image" "sentiment_backend" {
  name = "drishtita/sentiment-backend:latest"
}

resource "docker_container" "sentiment_container" {
  image = docker_image.sentiment_backend.image_id
  name  = "terraform-sentiment-container"

  ports {
    internal = 8000
    external = 8002
  }
}